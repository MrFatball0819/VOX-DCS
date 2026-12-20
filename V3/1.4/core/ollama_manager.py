import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request


class OllamaManager:
    API_ROOT = "http://127.0.0.1:11434"
    SERVER_START_TIMEOUT = 30

    def __init__(self, on_status=None, executable=None):
        self.on_status = on_status
        self.executable = executable
        self._owned_process = None
        self._process_lock = threading.Lock()
        self._stopping = threading.Event()
        self._settings_lock = threading.Lock()
        self._settings_changed = threading.Event()
        self._desired_settings = None
        self._startup_thread = None

    def _status(self, message):
        if self.on_status is not None and not self._stopping.is_set():
            self.on_status(message)

    def _runtime_option_enabled(self, index):
        with self._settings_lock:
            settings = self._desired_settings
        return settings is None or settings[index]

    def _find_executable(self):
        if self.executable is not None:
            return self.executable

        executable = shutil.which("ollama")
        if executable:
            return executable

        if os.name == "nt":
            local_app_data = os.environ.get("LOCALAPPDATA")
            program_files = os.environ.get("ProgramFiles")
            candidates = []
            if local_app_data:
                candidates.append(
                    Path(local_app_data) / "Programs" / "Ollama" / "ollama.exe"
                )
            if program_files:
                candidates.append(Path(program_files) / "Ollama" / "ollama.exe")
            for candidate in candidates:
                if candidate.is_file():
                    return str(candidate)
        raise FileNotFoundError(
            "Could not find the Ollama executable. Install Ollama or add it to PATH."
        )

    def _get_models(self):
        request = urllib.request.Request(f"{self.API_ROOT}/api/tags", method="GET")
        try:
            with urllib.request.urlopen(request, timeout=2) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            return None
        if not isinstance(result, dict) or not isinstance(result.get("models"), list):
            raise ValueError("Ollama returned an invalid model-list response.")
        return result["models"]

    def list_installed_models(self):
        models = self._get_models()
        if models is None:
            raise ConnectionError("Could not connect to the local Ollama server.")
        names = set()
        for entry in models:
            if not isinstance(entry, dict):
                raise ValueError("Ollama returned an invalid model entry.")
            name = entry.get("name") or entry.get("model")
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Ollama returned a model without a valid name.")
            names.add(name.strip())
        return sorted(names, key=str.casefold)

    def _start_server(self):
        executable = self._find_executable()
        creation_flags = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        )
        process = subprocess.Popen(
            [executable, "serve"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
        )
        with self._process_lock:
            if self._stopping.is_set():
                process.terminate()
                process.wait(timeout=5)
                return
            self._owned_process = process
        self._status("Started Ollama server; waiting for it to become ready.")

        deadline = time.monotonic() + self.SERVER_START_TIMEOUT
        while time.monotonic() < deadline:
            if self._stopping.is_set():
                raise RuntimeError("Ollama startup was canceled during shutdown.")
            if not self._runtime_option_enabled(0):
                raise RuntimeError(
                    "Ollama startup was canceled because it was disabled."
                )
            if process.poll() is not None:
                raise RuntimeError(
                    "The Ollama server process exited before its API became ready."
                )
            models = self._get_models()
            if models is not None:
                return models
            time.sleep(0.5)
        raise TimeoutError(
            f"Ollama API did not become ready within {self.SERVER_START_TIMEOUT} seconds."
        )

    def _download_model(self, model):
        self._status(f"Downloading Ollama model {model}; this may take a while.")
        request = urllib.request.Request(
            f"{self.API_ROOT}/api/pull",
            data=json.dumps({"name": model, "stream": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        last_status = None
        with urllib.request.urlopen(request, timeout=1800) as response:
            for raw_line in response:
                if self._stopping.is_set():
                    raise RuntimeError("Ollama model download canceled during shutdown.")
                if not self._runtime_option_enabled(1):
                    raise RuntimeError(
                        "Ollama model download was canceled because it was "
                        "disabled."
                    )
                if not raw_line.strip():
                    continue
                update = json.loads(raw_line.decode("utf-8"))
                if not isinstance(update, dict):
                    raise ValueError("Ollama returned an invalid model-download update.")
                if update.get("error"):
                    raise RuntimeError(
                        f"Ollama could not download {model}: {update['error']}"
                    )
                status = update.get("status")
                if isinstance(status, str) and status != last_status:
                    self._status(f"Ollama model {model}: {status}.")
                    last_status = status

    def _warm_model(self, model, cpu_only, cpu_threads=None):
        self._status(f"Loading Ollama model {model} into memory.")
        options = {"num_predict": 1}
        if cpu_threads is not None:
            options["num_thread"] = cpu_threads
        if cpu_only:
            options["num_gpu"] = 0
        request = urllib.request.Request(
            f"{self.API_ROOT}/api/chat",
            data=json.dumps(
                {
                    "model": model,
                    "messages": [{"role": "user", "content": "Ready."}],
                    "stream": False,
                    "keep_alive": -1,
                    "options": options,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"Ollama could not load model {model}: "
                f"{detail or error.reason}"
            ) from error
        if not isinstance(result, dict) or result.get("error"):
            detail = result.get("error") if isinstance(result, dict) else None
            raise RuntimeError(
                f"Ollama returned an invalid model warm-up response: "
                f"{detail or result!r}"
            )

    def prepare(
        self,
        start_server,
        download_model,
        model,
        cpu_only=True,
        cpu_threads=None,
    ):
        if self._stopping.is_set() or not (start_server or download_model):
            return

        models = self._get_models()
        if models is None:
            if not start_server:
                raise ConnectionError(
                    "Ollama is not running. Enable 'Start Ollama with VOX-DCS' "
                    "to start it automatically."
                )
            models = self._start_server()

        model_installed = any(
            isinstance(entry, dict)
            and model in {entry.get("name"), entry.get("model")}
            for entry in models
        )
        if not model_installed:
            if not download_model:
                raise FileNotFoundError(
                    f"Ollama model {model} is not installed. Enable "
                    "'Download intent model if missing' to download it."
                )
            self._download_model(model)
            if self._stopping.is_set():
                return

        self._warm_model(model, cpu_only, cpu_threads)
        if not self._stopping.is_set():
            self._status(
                f"Ollama model {model} is loaded and will stay resident."
            )

    def update_settings(
        self,
        start_server,
        download_model,
        model,
        cpu_only=True,
        cpu_threads=4,
    ):
        if (
            not isinstance(cpu_threads, int)
            or isinstance(cpu_threads, bool)
            or cpu_threads not in {2, 4, 6, 8}
        ):
            raise ValueError(
                "CPU inference threads must be one of 2, 4, 6, or 8."
            )
        settings = (
            bool(start_server),
            bool(download_model),
            model,
            bool(cpu_only),
            cpu_threads,
        )
        with self._settings_lock:
            if settings == self._desired_settings:
                return
            self._desired_settings = settings
            self._stopping.clear()
            self._settings_changed.set()
            self._start_settings_worker_locked()

    def _start_settings_worker_locked(self):
        if self._startup_thread is not None and self._startup_thread.is_alive():
            return
        self._startup_thread = threading.Thread(
            target=self._settings_worker,
            name="Ollama settings",
            daemon=True,
        )
        self._startup_thread.start()

    def _settings_worker(self):
        try:
            while not self._stopping.is_set():
                self._settings_changed.wait()
                if self._stopping.is_set():
                    return
                with self._settings_lock:
                    self._settings_changed.clear()
                    settings = self._desired_settings
                if settings is None:
                    continue
                start_server, download_model, model, cpu_only, cpu_threads = (
                    settings
                )
                try:
                    self.prepare(
                        start_server,
                        download_model,
                        model,
                        cpu_only,
                        cpu_threads,
                    )
                    if not start_server:
                        self._stop_owned_process()
                except (
                    OSError,
                    TimeoutError,
                    urllib.error.URLError,
                    ValueError,
                    RuntimeError,
                ) as error:
                    self._status(f"Ollama settings update failed: {error}")
        finally:
            with self._settings_lock:
                if self._startup_thread is threading.current_thread():
                    self._startup_thread = None
                if (
                    self._settings_changed.is_set()
                    and not self._stopping.is_set()
                ):
                    self._start_settings_worker_locked()

    def stop(self):
        self._stopping.set()
        self._settings_changed.set()
        self._stop_owned_process()

    def _stop_owned_process(self):
        with self._process_lock:
            process = self._owned_process
            self._owned_process = None

        if process is None:
            return

        if os.name == "nt":
            try:
                result = subprocess.run(
                    [
                        "taskkill",
                        "/PID",
                        str(process.pid),
                        "/T",
                        "/F",
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=10,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as error:
                print(
                    "[OLLAMA ERROR] Could not stop the owned Ollama "
                    f"process tree: {error}"
                )
            else:
                if result.returncode == 0:
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        print(
                            "[OLLAMA ERROR] The Ollama process tree was "
                            "terminated, but its parent did not exit in time."
                        )
                    return
                detail = (result.stderr or result.stdout or "").strip()
                print(
                    "[OLLAMA] Could not terminate the full process tree "
                    f"(taskkill exit {result.returncode})"
                    + (f": {detail}" if detail else ".")
                )

        if process.poll() is not None:
            return

        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
