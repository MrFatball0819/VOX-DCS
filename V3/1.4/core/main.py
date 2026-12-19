import os
import sys
import json
import threading
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from queue import Empty, Queue

if sys.stderr is None:  # Windowed builds have no console for download progress.
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

# --- SELF-HEALING PATCH FOR PYTHON 3.13 VENV TCL/TK BUG ---
if 'TCL_LIBRARY' not in os.environ or 'TK_LIBRARY' not in os.environ:
    base_dir = getattr(sys, 'base_prefix', sys.prefix)
    tcl_path = os.path.join(base_dir, 'tcl', 'tcl8.6')
    tk_path = os.path.join(base_dir, 'tcl', 'tk8.6')
    if os.path.exists(tcl_path):
        os.environ['TCL_LIBRARY'] = tcl_path
    if os.path.exists(tk_path):
        os.environ['TK_LIBRARY'] = tk_path
# ---------------------------------------------------------

from app_gui import F14JesterGUI
from dcs_monitor import DCSLifecycleMonitor
from jester_voice import JesterVoiceEngine
from jester_actions import DCSActionExecutor
from jester_state import JesterStateEngine
from failed_command_recorder import (
    FailedCommandRecorder,
    TrainingRecordingRecorder,
)
from recognition_data import RecognitionDataRecorder
from ollama_manager import OllamaManager
from dcs_notification import notify_unmatched_command
from dcs_binding_reader import (
    load_f14_pilot_command_categories,
    translate_pilot_categories,
)

CONFIG_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "VOX-DCS"
CONFIG_FILE = CONFIG_DIR / "config.json"
DEBUG_LOG_FILE = CONFIG_DIR / "debug.log"
FAILED_COMMANDS_DIR = CONFIG_DIR / "unresolved_commands"
TRAINING_RECORDINGS_DIR = CONFIG_DIR / "training_recordings"
RECOGNITION_RESULTS_FILE = CONFIG_DIR / "transcription_results.jsonl"

class JesterAssistantApp(F14JesterGUI):
    def __init__(self):
        super().__init__()
        self.debug_logging = False
        self.debug_log_lock = threading.Lock()
        self.recognition_backend = "faster_whisper_small_en"
        self.use_whisper_prompt = True
        self.ollama_cpu_only = True
        self.cpu_inference_threads = 4
        self.ollama_cpu_threads = 4
        self.start_ollama_with_app = False
        self.download_ollama_model = False
        self.enable_ollama_intent_fallback = True
        self.ollama_intent_model = DCSActionExecutor.INTENT_MODEL
        self.record_training_audio = False
        self.dcs_notification_enabled = False
        self.enabled_pilot_command_categories = []
        self._ollama_runtime_settings = None
        self.microphone_device_index = None
        self.microphone_device_name = None
        self.microphone_device_host_api = None
        self.microphone_boost_db = 0
        self.microphone_selection_needs_reselect = False
        self.load_ics_config()
        self.set_ollama_model_options([], self.ollama_intent_model)
        if self.dcs_notification_enabled:
            self.dcs_notification_switch.select()
        else:
            self.dcs_notification_switch.deselect()
        available_pilot_categories = load_f14_pilot_command_categories()
        if available_pilot_categories is not None:
            self.enabled_pilot_command_categories = translate_pilot_categories(
                self.enabled_pilot_command_categories
            )
        self.enabled_pilot_command_categories = (
            self.set_pilot_command_categories(
                available_pilot_categories,
                self.enabled_pilot_command_categories,
            )
        )
        self.set_microphone_boost_db(self.microphone_boost_db)
        self.refresh_microphone_devices(
            self.microphone_device_index,
            self.microphone_device_name,
            self.microphone_device_host_api,
        )
        self.set_recognition_settings(
            self.recognition_backend,
            self.use_whisper_prompt,
            self.ollama_cpu_only,
            self.start_ollama_with_app,
            self.download_ollama_model,
            self.cpu_inference_threads,
            self.enable_ollama_intent_fallback,
            self.record_training_audio,
            self.ollama_cpu_threads,
        )
        if self.recognition_backend_migration_notice:
            self.log_state(self.recognition_backend_migration_notice)
            self.update_recognition_status(
                self.recognition_backend_migration_notice, "orange"
            )
        self.recognition_data_recorder = RecognitionDataRecorder(
            RECOGNITION_RESULTS_FILE
        )
        self.training_recording_recorder = TrainingRecordingRecorder(
            TRAINING_RECORDINGS_DIR
        )

        # Direct callbacks - app_gui handles thread-safe dispatch via self.after inside its methods
        self.state_engine = JesterStateEngine(
            on_state_change=lambda msg: self.log_state(f"[StateEngine] {msg}"),
            on_ui_update=self.update_jester_ui
        )

        self.action_executor = DCSActionExecutor(
            on_log=lambda msg: self.log_state(msg if msg.startswith("[") else f"[Action] {msg}"),
            on_unresolved=FailedCommandRecorder(FAILED_COMMANDS_DIR).record,
            get_telemetry_summary_func=self.state_engine.get_current_context_summary,
            ollama_cpu_only=self.ollama_cpu_only,
            ollama_cpu_threads=self.ollama_cpu_threads,
            enable_ollama_intent_fallback=(
                self.enable_ollama_intent_fallback
            ),
            enabled_pilot_command_categories=(
                self.enabled_pilot_command_categories
            ),
            intent_model=self.ollama_intent_model,
        )
        self._ollama_shutting_down = threading.Event()
        self.ollama_manager = OllamaManager(
            on_status=self._on_ollama_status,
        )
        self._ollama_model_results = Queue()
        self._ollama_model_refreshing = False
        self.log_state(
            "[Voice] Unresolved command recordings are saved locally to "
            f"{FAILED_COMMANDS_DIR}; keeping the latest "
            f"{FailedCommandRecorder.MAX_RECORDINGS}."
        )

        self.after(200, self.start_background_services)
        self.after(500, self.on_refresh_ollama_models)

    def on_list_voice_corrections(self):
        return self.action_executor.list_voice_corrections()

    def on_save_voice_correction(self, recognized, intended):
        self.action_executor.save_voice_correction(recognized, intended)

    def on_delete_voice_correction(self, recognized):
        self.action_executor.delete_voice_correction(recognized)

    def load_ics_config(self):
        """Loads saved ICS PTT and debug logging settings from config.json."""
        self.recognition_backend_migration_notice = None
        try:
            data = {}
            if CONFIG_FILE.exists():
                with open(CONFIG_FILE, "r") as f:
                    data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("config.json must contain a JSON object.")

            self.debug_logging = data.get("debug_logging", True) is True
            backend = data.get(
                "recognition_backend",
                "faster_whisper_small_en",
            )
            config_changed = False
            if backend in (
                "sherpa_onnx_sense_voice",
                "sherpa_onnx_jester_experimental",
            ):
                self.recognition_backend_migration_notice = (
                    f"[CONFIG] Removed ASR backend {backend!r}; switched to "
                    "faster-whisper small.en (CPU)."
                )
                print(self.recognition_backend_migration_notice)
                backend = "faster_whisper_small_en"
                data["recognition_backend"] = backend
                config_changed = True
            self.recognition_backend = (
                backend
                if isinstance(backend, str)
                and backend
                in {
                    "whisper_small_en",
                    "faster_whisper_small_en",
                    "faster_whisper_medium_en",
                    "sherpa_parakeet_v2_int8",
                    "sherpa_onnx_jester_synthetic",
                }
                else "faster_whisper_small_en"
            )
            if data.get("faster_whisper_cuda_migration_done") is not True:
                migrate_cpu_whisper = (
                    self.recognition_backend == "whisper_small_en"
                )
                if migrate_cpu_whisper:
                    self.recognition_backend = "faster_whisper_small_en"
                    data["recognition_backend"] = self.recognition_backend
                data["faster_whisper_cuda_migration_done"] = True
                config_changed = True
                if migrate_cpu_whisper:
                    print(
                        "[CONFIG] Migrated CPU Whisper selection to "
                        "faster-whisper with CUDA detection and CPU fallback."
                    )
            if config_changed and CONFIG_FILE.exists():
                with open(CONFIG_FILE, "w", encoding="utf-8") as config_file:
                    json.dump(data, config_file, indent=2)
            self.use_whisper_prompt = (
                data.get("use_whisper_prompt", True) is True
            )
            self.ollama_cpu_only = data.get("ollama_cpu_only", True) is True
            cpu_inference_threads = data.get("cpu_inference_threads", 4)
            if (
                isinstance(cpu_inference_threads, int)
                and not isinstance(cpu_inference_threads, bool)
                and cpu_inference_threads in {2, 4, 6, 8}
            ):
                self.cpu_inference_threads = cpu_inference_threads
            else:
                self.cpu_inference_threads = 4
                print(
                    "[CONFIG] Invalid CPU inference thread limit; "
                    "using 4 threads."
                )
            ollama_cpu_threads = data.get(
                "ollama_cpu_threads", self.cpu_inference_threads
            )
            if (
                isinstance(ollama_cpu_threads, int)
                and not isinstance(ollama_cpu_threads, bool)
                and ollama_cpu_threads in {2, 4, 6, 8}
            ):
                self.ollama_cpu_threads = ollama_cpu_threads
            else:
                self.ollama_cpu_threads = self.cpu_inference_threads
                print(
                    "[CONFIG] Invalid Ollama CPU thread limit; "
                    f"using {self.ollama_cpu_threads} threads."
                )
            self.start_ollama_with_app = (
                data.get("start_ollama_with_app", False) is True
            )
            self.download_ollama_model = (
                data.get("download_ollama_model", False) is True
            )
            self.enable_ollama_intent_fallback = (
                data.get("enable_ollama_intent_fallback", True) is True
            )
            intent_model = data.get(
                "ollama_intent_model", DCSActionExecutor.INTENT_MODEL
            )
            if isinstance(intent_model, str) and intent_model.strip():
                self.ollama_intent_model = intent_model.strip()
            else:
                self.ollama_intent_model = DCSActionExecutor.INTENT_MODEL
                print("[CONFIG] Invalid Ollama intent model; using the default.")
            self.record_training_audio = (
                data.get("record_training_audio", False) is True
            )
            self.dcs_notification_enabled = (
                data.get("dcs_notification_enabled", False) is True
            )
            pilot_categories = data.get(
                "enabled_pilot_command_categories",
                [],
            )
            if isinstance(pilot_categories, list) and all(
                isinstance(category, str) and category.strip()
                for category in pilot_categories
            ):
                self.enabled_pilot_command_categories = sorted(
                    set(pilot_categories),
                    key=str.casefold,
                )
            else:
                self.enabled_pilot_command_categories = []
                print(
                    "[CONFIG] Invalid pilot command categories; "
                    "using none."
                )
            microphone_boost_db = data.get("microphone_boost_db", 0)
            if (
                isinstance(microphone_boost_db, int)
                and not isinstance(microphone_boost_db, bool)
                and 0 <= microphone_boost_db <= 20
            ):
                self.microphone_boost_db = microphone_boost_db
            else:
                print(
                    "[CONFIG] Invalid microphone boost; using 0 dB."
                )
                self.microphone_boost_db = 0
            microphone_device_index = data.get("microphone_device_index")
            microphone_device_name = data.get("microphone_device_name")
            microphone_device_host_api = data.get(
                "microphone_device_host_api"
            )
            if (
                isinstance(microphone_device_name, str)
                and microphone_device_name
                and isinstance(microphone_device_host_api, str)
                and microphone_device_host_api
            ):
                self.microphone_device_name = microphone_device_name
                self.microphone_device_host_api = microphone_device_host_api
            elif (
                isinstance(microphone_device_index, int)
                and not isinstance(microphone_device_index, bool)
                and microphone_device_index >= 0
            ):
                print(
                    "[CONFIG] Discarding legacy microphone device index; "
                    "device indices are not stable across runs. "
                    "Select the microphone again."
                )
                self.microphone_selection_needs_reselect = True
                self.microphone_device_index = None
                self.microphone_device_name = None
                self.microphone_device_host_api = None
            saved_binding = data.get("ics_binding", "")
            if (
                isinstance(saved_binding, str)
                and saved_binding.startswith("Key_")
            ):
                print(
                    "[CONFIG] Ignoring legacy keyboard PTT binding; "
                    "bind a HOTAS button instead."
                )
                saved_binding = ""
            self.entry_ics.delete(0, "end")
            self.entry_ics.insert(0, saved_binding)
            print(f"[CONFIG] Loaded saved PTT binding: {saved_binding}")
            print(
                f"[CONFIG] Timestamped debug logging is "
                f"{'enabled' if self.debug_logging else 'disabled'}."
            )
        except Exception as e:
            print(f"[CONFIG] Could not load config: {e}")

    def save_ics_config(self):
        """Saves settings while preserving other config.json entries."""
        self._last_config_save_error = None
        try:
            current_binding = self.entry_ics.get().strip()
            data = {}
            if CONFIG_FILE.exists():
                with open(CONFIG_FILE, "r") as f:
                    data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("config.json must contain a JSON object.")
            data["ics_binding"] = current_binding
            data["debug_logging"] = self.debug_logging
            data["recognition_backend"] = self.recognition_backend
            data["faster_whisper_cuda_migration_done"] = True
            data["use_whisper_prompt"] = self.use_whisper_prompt
            data["ollama_cpu_only"] = self.ollama_cpu_only
            data["cpu_inference_threads"] = self.cpu_inference_threads
            data["ollama_cpu_threads"] = self.ollama_cpu_threads
            data["start_ollama_with_app"] = self.start_ollama_with_app
            data["download_ollama_model"] = self.download_ollama_model
            data["enable_ollama_intent_fallback"] = (
                self.enable_ollama_intent_fallback
            )
            data["ollama_intent_model"] = self.ollama_intent_model
            data["record_training_audio"] = self.record_training_audio
            data["dcs_notification_enabled"] = self.dcs_notification_enabled
            data["enabled_pilot_command_categories"] = (
                self.enabled_pilot_command_categories
            )
            data["microphone_device_index"] = self.microphone_device_index
            data["microphone_device_name"] = self.microphone_device_name
            data["microphone_device_host_api"] = (
                self.microphone_device_host_api
            )
            data["microphone_boost_db"] = self.microphone_boost_db
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            with open(CONFIG_FILE, "w") as f:
                json.dump(data, f, indent=2)
            print(f"[CONFIG] Saved active PTT binding: {current_binding}")
            return True
        except Exception as e:
            self._last_config_save_error = str(e)
            print(f"[CONFIG] Could not save config: {e}")
            return False

    def _write_debug_log(self, category, message):
        if not self.debug_logging:
            return

        timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        try:
            with self.debug_log_lock:
                CONFIG_DIR.mkdir(parents=True, exist_ok=True)
                with DEBUG_LOG_FILE.open("a", encoding="utf-8") as log_file:
                    log_file.write(f"{timestamp} [{category}] {message}\n")
        except OSError as error:
            print(f"[DEBUG LOG ERROR] Could not write {DEBUG_LOG_FILE}: {error}")

    def log_state(self, message):
        self._write_debug_log("STATE", message)
        super().log_state(message)

    def log_stream(self, message):
        self._write_debug_log("STREAM", message)
        super().log_stream(message)

    def finish_binding(self, key_str):
        """Overrides app_gui.finish_binding to immediately save binding to config.json."""
        super().finish_binding(key_str)
        if key_str != "Timeout":
            self.save_ics_config()

    def start_background_services(self):
        """Starts background network and voice threads safely."""
        self._apply_ollama_runtime_settings()
        self.monitor = DCSLifecycleMonitor(
            on_status_update=self.update_status_labels,
            on_stream_log=lambda msg: self.log_stream(f"[Lifecycle] {msg}"),
            on_telemetry_data=self.handle_telemetry
        )
        self.monitor.start()

        self.voice_engine = JesterVoiceEngine(
            get_active_binding_func=lambda: self.entry_ics.get().strip(),
            on_transcription=self.handle_voice_transcript,
            get_menu_vocabulary_func=self.action_executor.get_whisper_context_terms,
            recognition_backend=self.recognition_backend,
            use_whisper_prompt=self.use_whisper_prompt,
            cpu_inference_threads=self.cpu_inference_threads,
            microphone_device_index=self.microphone_device_index,
            microphone_device_name=self.microphone_device_name,
            microphone_device_host_api=self.microphone_device_host_api,
            microphone_boost_db=self.microphone_boost_db,
            on_status_update=self.update_recognition_status,
            on_voice_activity=self.action_executor.set_voice_pipeline_active,
            get_retry_vocabulary_func=(
                self.action_executor.get_whisper_retry_terms
            ),
        )
        self.voice_engine.start()

    def _apply_ollama_runtime_settings(self):
        settings = (
            self.start_ollama_with_app
            and self.enable_ollama_intent_fallback,
            self.download_ollama_model
            and self.enable_ollama_intent_fallback,
            getattr(self, "ollama_intent_model", DCSActionExecutor.INTENT_MODEL),
            self.ollama_cpu_only,
            self.ollama_cpu_threads,
        )
        if settings == self._ollama_runtime_settings:
            return
        self._ollama_runtime_settings = settings
        self.ollama_manager.update_settings(*settings)

    def on_refresh_ollama_models(self):
        if self._ollama_model_refreshing:
            return
        self._ollama_model_refreshing = True
        self.ollama_model_refresh_button.configure(state="disabled")
        self.ollama_model_status.configure(
            text="Checking installed Ollama models...", text_color="gray"
        )
        threading.Thread(
            target=self._load_ollama_models,
            name="Ollama model list",
            daemon=True,
        ).start()
        self.after(100, self._poll_ollama_models)

    def _load_ollama_models(self):
        try:
            models = self.ollama_manager.list_installed_models()
        except (OSError, ValueError, HTTPException) as error:
            self._ollama_model_results.put((None, str(error)))
        else:
            self._ollama_model_results.put((models, None))

    def _poll_ollama_models(self):
        try:
            models, error = self._ollama_model_results.get_nowait()
        except Empty:
            if not self._ollama_shutting_down.is_set():
                self.after(100, self._poll_ollama_models)
            return
        self._ollama_model_refreshing = False
        self.ollama_model_refresh_button.configure(state="normal")
        if error is not None:
            message = f"Could not list Ollama models: {error}"
            self.ollama_model_status.configure(text=message, text_color="#EF4444")
            self.log_state(f"[OLLAMA ERROR] {message}")
            return

        self.set_ollama_model_options(models, self.ollama_intent_model)
        if not models:
            message = "No Ollama models installed. Install a model and refresh."
            color = "#F59E0B"
        elif self.ollama_intent_model not in models:
            message = "The selected model is not installed. Select a model or install it."
            color = "#F59E0B"
        else:
            message = "Installed Ollama models loaded."
            color = "gray"
        self.ollama_model_status.configure(text=message, text_color=color)

    def on_ollama_intent_model_changed(self, model):
        if not isinstance(model, str) or not model.strip():
            self.ollama_model_menu.set(self.ollama_intent_model)
            self.ollama_model_status.configure(
                text="Select a valid Ollama model.", text_color="#EF4444"
            )
            return
        model = model.strip()
        previous_model = self.ollama_intent_model
        if model == previous_model:
            return
        self.ollama_intent_model = model
        if not self.save_ics_config():
            self.ollama_intent_model = previous_model
            self.ollama_model_menu.set(previous_model)
            self.ollama_model_status.configure(
                text=f"Could not save model selection: {self._last_config_save_error}",
                text_color="#EF4444",
            )
            return
        self.action_executor.update_intent_model(model)
        self._apply_ollama_runtime_settings()
        self.ollama_model_status.configure(
            text=f"Selected {model}. New commands will use this model.",
            text_color="gray",
        )

    def on_recognition_settings_changed(
        self,
        backend,
        use_whisper_prompt,
        ollama_cpu_only,
        start_ollama_with_app,
        download_ollama_model,
        cpu_inference_threads=4,
        enable_ollama_intent_fallback=True,
        record_training_audio=False,
        ollama_cpu_threads=4,
    ):
        self.recognition_backend = backend
        self.use_whisper_prompt = use_whisper_prompt
        self.ollama_cpu_only = ollama_cpu_only
        self.cpu_inference_threads = cpu_inference_threads
        self.ollama_cpu_threads = ollama_cpu_threads
        self.start_ollama_with_app = start_ollama_with_app
        self.download_ollama_model = download_ollama_model
        self.enable_ollama_intent_fallback = (
            bool(enable_ollama_intent_fallback)
        )
        self.record_training_audio = bool(record_training_audio)
        self.save_ics_config()
        voice_engine = getattr(self, "voice_engine", None)
        if voice_engine is not None:
            voice_engine.update_recognition_settings(
                backend,
                use_whisper_prompt,
                cpu_inference_threads,
            )
        action_executor = getattr(self, "action_executor", None)
        if action_executor is not None:
            action_executor.update_ollama_cpu_only(
                ollama_cpu_only,
                ollama_cpu_threads,
            )
        self._apply_ollama_runtime_settings()

    def on_llm_intent_fallback_changed(self, enabled):
        self.enable_ollama_intent_fallback = bool(enabled)
        self.save_ics_config()
        action_executor = getattr(self, "action_executor", None)
        if action_executor is not None:
            action_executor.update_llm_intent_fallback(enabled)
        self._apply_ollama_runtime_settings()

    def on_training_recordings_changed(self, enabled):
        self.record_training_audio = bool(enabled)
        self.save_ics_config()
        self.log_state(
            "[VOICE] Recording all voice samples for ASR training "
            f"is {'enabled' if enabled else 'disabled'}."
        )

    def on_dcs_notification_changed(self, enabled):
        self.dcs_notification_enabled = bool(enabled)
        self.save_ics_config()

    def on_pilot_command_categories_changed(self, categories):
        self.enabled_pilot_command_categories = sorted(
            set(categories),
            key=str.casefold,
        )
        self.save_ics_config()
        action_executor = getattr(self, "action_executor", None)
        if action_executor is not None:
            action_executor.update_pilot_command_categories(
                self.enabled_pilot_command_categories
            )

    def on_microphone_device_changed(self, device_index):
        self.microphone_device_index = device_index
        self.microphone_selection_needs_reselect = False
        if device_index is None:
            self.microphone_device_name = None
            self.microphone_device_host_api = None
        else:
            (
                self.microphone_device_name,
                self.microphone_device_host_api,
            ) = self.microphone_device_info[device_index]
        self.save_ics_config()
        device_name = self.microphone_devices.get(
            device_index,
            "System Default",
        )
        voice_engine = getattr(self, "voice_engine", None)
        if voice_engine is not None:
            voice_engine.set_microphone_device(
                self.microphone_device_index,
                self.microphone_device_name,
                self.microphone_device_host_api,
            )
        self.update_recognition_status(
            f"Selected microphone: {device_name}. Switching input now.",
            "gray",
        )
        self.lbl_microphone_status.configure(
            text=(
                "Microphone changes apply immediately. If disconnected, "
                "VOX-DCS will keep monitoring and reconnect automatically."
            ),
            text_color="gray",
        )

    def on_microphone_boost_changed(self, boost_db):
        self.microphone_boost_db = boost_db
        self.save_ics_config()
        voice_engine = getattr(self, "voice_engine", None)
        if voice_engine is not None:
            voice_engine.set_microphone_boost_db(boost_db)

    def _on_ollama_status(self, message):
        if not self._ollama_shutting_down.is_set():
            self.log_state(f"[Ollama] {message}")

    def _record_recognition_result(
        self,
        metadata,
        transcript,
        parser_text,
        result_category,
        action_logs,
        command_diagnostics=None,
    ):
        try:
            telemetry_state = self.state_engine.get_current_context_summary()
        except Exception as error:
            telemetry_state = None
            self.log_state(
                f"[VOICE DATA ERROR] Could not capture telemetry context: {error}"
            )
        record = {
            **metadata,
            "transcript": transcript,
            "parser_text": parser_text,
            "result_category": result_category,
            "action_logs": action_logs,
            "telemetry": telemetry_state,
        }
        if command_diagnostics is not None:
            record["command_diagnostics"] = command_diagnostics
        try:
            self.recognition_data_recorder.append(record)
        except (OSError, TypeError, ValueError) as error:
            self.log_state(
                f"[VOICE DATA ERROR] Could not save recognition result to "
                f"{RECOGNITION_RESULTS_FILE}: {error}"
            )

    def handle_voice_transcript(
        self,
        message,
        audio_samples=None,
        recognition_metadata=None,
    ):
        """Routes voice events and transcripts directly to the Activity/State feed."""
        self.log_state(f"[Voice] {message}")

        if recognition_metadata is not None:
            transcript = recognition_metadata.get("transcript", "")
            parser_text = ""
            action_logs = []
            command_diagnostics = None
            result_category = recognition_metadata.get(
                "result_category",
                "transcription_error",
            )
            if (
                recognition_metadata.get("transcription_status") == "ok"
                and isinstance(transcript, str)
                and transcript.strip()
            ):
                try:
                    action_logs = self.action_executor.execute_command(
                        transcript,
                        audio_samples,
                        allow_intent_model=False,
                        record_unresolved=False,
                    )
                    command_diagnostics = dict(
                        self.action_executor.last_command_diagnostics
                    )
                    first_pass_transcript = transcript
                    retry_required = self._should_retry_recognition(
                        action_logs
                    )
                    domain = (
                        self.action_executor.get_recognition_domain(
                            first_pass_transcript
                        )
                    )
                    retry_qualified = (
                        retry_required
                        and self.action_executor.has_recognition_retry_evidence(
                            first_pass_transcript
                        )
                    )
                    retry_attempted = retry_required and retry_qualified
                    if retry_required and not retry_qualified:
                        recognition_metadata["retry"] = {
                            "attempted": False,
                            "domain": domain,
                            "reason": "unqualified_transcript",
                        }
                        self.log_state(
                            "[VOICE] Recognition retry skipped; transcript "
                            "had no qualified command evidence."
                        )
                    elif not retry_required:
                        recognition_metadata["retry"] = {
                            "attempted": False,
                            "domain": domain,
                        }

                    if retry_attempted:
                        recognition_metadata["first_pass_transcript"] = (
                            first_pass_transcript
                        )
                        retry_result = None
                        if audio_samples is not None:
                            try:
                                retry_result = (
                                    self.voice_engine.retranscribe_audio(
                                        audio_samples,
                                        domain,
                                        first_pass_transcript,
                                    )
                                )
                            except Exception as error:
                                self.log_state(
                                    "[VOICE ERROR] Category-aware retry "
                                    f"failed: {type(error).__name__}: {error}"
                                )
                        if retry_result is not None:
                            retry_transcript = retry_result["transcript"]
                            recognition_metadata["retry"] = {
                                **retry_result,
                                "attempted": True,
                            }
                            self.log_state(
                                "[VOICE] Recognition retry used "
                                f"{domain or 'generic'} vocabulary: "
                                f"{retry_transcript!r}."
                            )
                            if retry_transcript.strip():
                                transcript = retry_transcript
                                action_logs = self.action_executor.execute_command(
                                    transcript,
                                    audio_samples,
                                    allow_intent_model=False,
                                    record_unresolved=False,
                                )
                                command_diagnostics = dict(
                                    self.action_executor.last_command_diagnostics
                                )
                        else:
                            recognition_metadata["retry"] = {
                                "attempted": False,
                                "domain": domain,
                            }

                        if (
                            retry_qualified
                            and self._should_retry_recognition(action_logs)
                        ):
                            action_logs = self.action_executor.execute_command(
                                transcript,
                                audio_samples,
                                allow_intent_model=True,
                                record_unresolved=False,
                            )
                            command_diagnostics = dict(
                                self.action_executor.last_command_diagnostics
                            )

                        if (
                            command_diagnostics["selected_action_id"] is None
                            and self._should_retry_recognition(action_logs)
                        ):
                            parser_text = (
                                self.action_executor._apply_voice_vocabulary(
                                    transcript
                                )
                            )
                            self.action_executor.record_unresolved_command(
                                transcript,
                                audio_samples,
                                parser_text=parser_text,
                            )
                    parser_text = self.action_executor._apply_voice_vocabulary(
                        transcript
                    )
                    joined_logs = "\n".join(action_logs).lower()
                    if any(
                        marker in joined_logs
                        for marker in (
                            "no matching keystroke",
                            "suppressed",
                            "could not be parsed",
                            "unavailable",
                        )
                    ) or (
                        command_diagnostics is not None
                        and command_diagnostics["selected_action_id"] is None
                        and self._should_retry_recognition(action_logs)
                    ):
                        result_category = "suppressed_or_unresolved"
                    elif action_logs:
                        result_category = "action_attempted"
                    else:
                        result_category = "no_action_result"
                except Exception as error:
                    result_category = "command_error"
                    action_logs.append(
                        f"[COMMAND ERROR] {type(error).__name__}: {error}"
                    )
                    self.log_state(
                        f"[COMMAND ERROR] Could not process transcript: {error}"
                    )
            if (
                self.dcs_notification_enabled
                and result_category == "suppressed_or_unresolved"
                and command_diagnostics is not None
                and command_diagnostics["selected_action_id"] is None
                and any(
                    "no matching keystroke found" in entry.lower()
                    for entry in action_logs
                )
                and not any("suppressed" in entry.lower() for entry in action_logs)
            ):
                try:
                    notify_unmatched_command()
                except OSError as error:
                    self.log_state(
                        "[DCS NOTIFICATION ERROR] Could not show the notice; "
                        f"check the optional hook and active mission: {error}"
                    )
            self._record_recognition_result(
                recognition_metadata,
                transcript,
                parser_text,
                result_category,
                action_logs,
                command_diagnostics,
            )
            if (
                getattr(self, "record_training_audio", False)
                and audio_samples is not None
            ):
                selected_action_id = (
                    command_diagnostics.get("selected_action_id")
                    if isinstance(command_diagnostics, dict)
                    else None
                )
                outcome = (
                    "success"
                    if selected_action_id is not None
                    else "failure"
                )
                try:
                    _, wav_path = (
                        self.training_recording_recorder.record(
                            outcome=outcome,
                            transcript=transcript,
                            parser_text=parser_text,
                            audio_samples=audio_samples,
                            sample_rate=recognition_metadata.get(
                                "sample_rate",
                                16000,
                            ),
                            recognition_metadata=recognition_metadata,
                            telemetry=self.state_engine
                            .get_current_context_summary(),
                        )
                    )
                    self.log_state(
                        f"[VOICE TRAINING] Recorded {outcome} sample: "
                        f"{wav_path}"
                    )
                except (OSError, TypeError, ValueError) as error:
                    self.log_state(
                        "[VOICE TRAINING ERROR] Could not save ASR "
                        f"training recording: {error}"
                    )
            return

        transcript_prefix = "[Jester Voice] You said:"
        if message.startswith(transcript_prefix):
            spoken_text = message[len(transcript_prefix):].strip()
            if len(spoken_text) >= 2 and spoken_text[0] == spoken_text[-1] == '"':
                spoken_text = spoken_text[1:-1]
            if spoken_text:
                self.action_executor.execute_command(spoken_text, audio_samples)
            else:
                self.log_state("[Voice Error] Received an empty transcript.")

    @staticmethod
    def _should_retry_recognition(action_logs):
        retry_markers = (
            "no matching keystroke found",
            "catapult intent fallback is disabled",
            "catapult intent model abstained",
            "catapult intent parsing failed",
            "catapult intent response is invalid",
            "catapult intent response has no content",
            "catapult intent model returned an unknown action",
            "catapult request did not identify",
        )
        return any(
            marker in log.lower()
            for log in action_logs
            for marker in retry_markers
        )

    def handle_telemetry(self, data):
        """Processes incoming JSON telemetry directly through JesterStateEngine."""
        aircraft_model = data.get("aircraft")
        if isinstance(aircraft_model, str) and aircraft_model.strip():
            self.action_executor.update_aircraft_model(
                aircraft_model,
                refresh_bindings=data.get("mission_start") is True,
            )
        self.state_engine.update_from_telemetry(data)
        if "11503" in data or "ant_trk" in data or "9370" in data or "satrk" in data:
            self.action_executor.update_radar_stt_state(
                self.state_engine.state["radar_lock_state"] == "LOCKED"
            )

    def destroy(self):
        """Save configuration automatically when the application closes."""
        self._ollama_shutting_down.set()
        ollama_manager = getattr(self, "ollama_manager", None)
        if ollama_manager is not None:
            ollama_manager.stop()
        self.save_ics_config()
        super().destroy()

if __name__ == "__main__":
    app = JesterAssistantApp()
    app.mainloop()