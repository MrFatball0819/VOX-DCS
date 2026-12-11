import json
import os
import queue
import subprocess
import tempfile
import threading
import time
import uuid
import wave
from pathlib import Path

import numpy as np


BACKEND_NAME = "NVIDIA Parakeet TDT 0.6B V2"
DEFAULT_WORKER_PYTHON = (
    Path(os.environ.get("LOCALAPPDATA", Path.home()))
    / "VOX-DCS"
    / "asr-bench-parakeet"
    / "Scripts"
    / "python.exe"
)


class ParakeetBackend:
    def __init__(self, on_log=None, cpu_inference_threads=4):
        if (
            not isinstance(cpu_inference_threads, int)
            or isinstance(cpu_inference_threads, bool)
            or cpu_inference_threads not in {2, 4, 6, 8}
        ):
            raise ValueError(
                "CPU inference threads must be one of 2, 4, 6, or 8."
            )
        self.on_log = on_log
        self.cpu_inference_threads = cpu_inference_threads
        self.process = None
        self.device = None
        self._running_cpu_inference_threads = None
        self.responses = queue.Queue()
        self.request_lock = threading.Lock()
        self._stderr_lines = []

    def set_cpu_inference_threads(self, cpu_inference_threads):
        if (
            not isinstance(cpu_inference_threads, int)
            or isinstance(cpu_inference_threads, bool)
            or cpu_inference_threads not in {2, 4, 6, 8}
        ):
            raise ValueError(
                "CPU inference threads must be one of 2, 4, 6, or 8."
            )
        self.cpu_inference_threads = cpu_inference_threads

    def _log(self, message):
        if self.on_log:
            self.on_log(message)

    def _wait_for_response(self, timeout, operation):
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Parakeet worker timed out during {operation} "
                    f"after {timeout} seconds."
                )
            try:
                return self.responses.get(timeout=min(remaining, 0.5))
            except queue.Empty:
                if self.process is None or self.process.poll() is not None:
                    raise RuntimeError(
                        f"Parakeet worker exited during {operation}."
                    )

    def start(self):
        if self.process is not None and self.process.poll() is None:
            if (
                self._running_cpu_inference_threads
                == self.cpu_inference_threads
            ):
                return
            self.stop()

        worker_python = Path(
            os.environ.get(
                "VOX_DCS_PARAKEET_PYTHON",
                str(DEFAULT_WORKER_PYTHON),
            )
        )
        if not worker_python.is_file():
            raise FileNotFoundError(
                "Parakeet Python environment not found. Set "
                "VOX_DCS_PARAKEET_PYTHON to the worker environment's "
                "python.exe, or install it at "
                f"{worker_python}. NVIDIA Parakeet requires the separate "
                "NeMo environment; Whisper and Sherpa remain available."
            )

        from resource_paths import get_application_resource_root

        worker_script = (
            get_application_resource_root() / "core" / "parakeet_worker.py"
        )
        if not worker_script.is_file():
            raise FileNotFoundError(
                f"Parakeet worker script not found: {worker_script}"
            )

        self.responses = queue.Queue()
        worker_env = os.environ.copy()
        worker_env["VOX_DCS_CPU_INFERENCE_THREADS"] = str(
            self.cpu_inference_threads
        )
        self._stderr_lines = []
        self.process = subprocess.Popen(
            [str(worker_python), "-u", str(worker_script)],
            env=worker_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        threading.Thread(
            target=self._read_stdout,
            daemon=True,
            name="Parakeet stdout reader",
        ).start()
        threading.Thread(
            target=self._read_stderr,
            daemon=True,
            name="Parakeet stderr reader",
        ).start()

        try:
            response = self._wait_for_response(240, "model startup")
        except Exception:
            self.stop()
            raise
        if response.get("type") != "ready":
            error = response.get("error", "Unexpected worker startup response.")
            if not error and self._stderr_lines:
                error = " ".join(self._stderr_lines[-5:])
            self.stop()
            raise RuntimeError(f"Parakeet worker failed to start: {error}")
        self.device = response.get("device")
        self._running_cpu_inference_threads = self.cpu_inference_threads
        self._log(
            f"[VOICE] {BACKEND_NAME} ready on "
            f"{self.device or 'unknown device'}."
        )

    def _read_stdout(self):
        process = self.process
        if process is None or process.stdout is None:
            return
        for raw_line in iter(process.stdout.readline, b""):
            try:
                response = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                self._log(
                    f"[VOICE ERROR] Invalid Parakeet worker response: {error}"
                )
                continue
            if isinstance(response, dict):
                self.responses.put(response)
            else:
                self._log(
                    "[VOICE ERROR] Parakeet worker returned a non-object response."
                )

    def _read_stderr(self):
        process = self.process
        if process is None or process.stderr is None:
            return
        for raw_line in iter(process.stderr.readline, b""):
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line:
                self._stderr_lines.append(line)
                self._log(f"[Parakeet] {line}")

    def transcribe(self, audio, sample_rate):
        if sample_rate != 16000:
            raise ValueError("Parakeet expects audio sampled at 16000 Hz.")
        self.start()
        wav_path = None
        try:
            with tempfile.NamedTemporaryFile(
                suffix=".wav",
                prefix="vox-parakeet-",
                delete=False,
            ) as temp_file:
                wav_path = Path(temp_file.name)
                pcm_samples = (
                    np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
                    * 32767
                ).astype("<i2")
                with wave.open(temp_file, "wb") as wav_file:
                    wav_file.setnchannels(1)
                    wav_file.setsampwidth(2)
                    wav_file.setframerate(sample_rate)
                    wav_file.writeframes(pcm_samples.tobytes())

            request_id = uuid.uuid4().hex
            with self.request_lock:
                if self.process is None or self.process.poll() is not None:
                    raise RuntimeError(
                        "Parakeet worker exited before transcription."
                    )
                request = {
                    "request_id": request_id,
                    "audio_path": str(wav_path),
                }
                self.process.stdin.write(
                    (json.dumps(request) + "\n").encode("utf-8")
                )
                self.process.stdin.flush()
                try:
                    response = self._wait_for_response(90, "transcription")
                except Exception:
                    self.stop()
                    raise

            if response.get("request_id") != request_id:
                raise RuntimeError(
                    "Parakeet worker returned a response for a different request."
                )
            if not response.get("ok"):
                raise RuntimeError(
                    response.get("error", "Parakeet transcription failed.")
                )
            transcript = response.get("transcript")
            if not isinstance(transcript, str):
                raise ValueError("Parakeet returned a non-text transcript.")
            return transcript.strip()
        finally:
            if wav_path is not None:
                try:
                    wav_path.unlink()
                except FileNotFoundError:
                    pass

    def stop(self):
        process = self.process
        self.process = None
        self._running_cpu_inference_threads = None
        if process is None:
            return
        if process.stdin is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
