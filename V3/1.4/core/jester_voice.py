import threading
import time
import json
import queue
import math
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import sounddevice as sd
import whisper
from audio_devices import get_input_device_aliases, resolve_input_device_index
from raw_input_listener import RawInputError, get_raw_input_listener
from resource_paths import get_application_resource_root
from whisper.tokenizer import get_tokenizer


class JesterVoiceEngine:
    MAX_PROMPT_TOKENS = 128
    MAX_STATIC_PROMPT_TOKENS = 88
    MAX_RETRY_HOTWORDS = 24
    SILENCE_RMS_THRESHOLD = 10 ** (-45 / 20)
    PTT_RELEASE_TAIL_SECONDS = 2.0
    FASTER_WHISPER_BACKENDS = {"faster_whisper_small_en", "faster_whisper_medium_en"}
    WHISPER_BACKENDS = FASTER_WHISPER_BACKENDS | {"whisper_small_en"}

    def __init__(
        self,
        get_active_binding_func,
        on_transcription,
        model_name="small.en",
        get_menu_vocabulary_func=None,
        recognition_backend="whisper_small_en",
        use_whisper_prompt=True,
        on_status_update=None,
        cpu_inference_threads=4,
        microphone_device_index=None,
        microphone_device_name=None,
        microphone_device_host_api=None,
        microphone_boost_db=0,
        on_voice_activity=None,
        get_retry_vocabulary_func=None,
    ):
        self.get_active_binding = get_active_binding_func
        self.on_transcription = on_transcription
        self.on_voice_activity = on_voice_activity
        self.model_name = model_name
        self.get_menu_vocabulary = get_menu_vocabulary_func
        self.get_retry_vocabulary = get_retry_vocabulary_func
        self.on_status_update = on_status_update
        self.recognition_settings_lock = threading.Lock()
        self.backend_lock = threading.RLock()
        self.recognition_inference_lock = threading.RLock()
        self.recognition_backend = recognition_backend
        self.use_whisper_prompt = use_whisper_prompt
        if (
            not isinstance(cpu_inference_threads, int)
            or isinstance(cpu_inference_threads, bool)
            or cpu_inference_threads not in {2, 4, 6, 8}
        ):
            raise ValueError(
                "CPU inference threads must be one of 2, 4, 6, or 8."
            )
        self.cpu_inference_threads = cpu_inference_threads
        if (
            microphone_device_index is not None
            and (
                not isinstance(microphone_device_index, int)
                or isinstance(microphone_device_index, bool)
                or microphone_device_index < 0
            )
        ):
            raise ValueError("Microphone device index must be a nonnegative integer or None.")
        self.microphone_device_index = microphone_device_index
        self.microphone_device_name = microphone_device_name
        self.microphone_device_host_api = microphone_device_host_api
        self._microphone_change_event = threading.Event()
        self._microphone_error = None
        self.set_microphone_boost_db(microphone_boost_db)
        self.parakeet_backend = None
        self.sherpa_parakeet_backend = None
        
        self.vocab_path = (
            get_application_resource_root() / "core" / "vocabulary.json"
        )
        
        self.model = None
        self.faster_whisper_model = None
        self.sherpa_backend = None
        self.faster_whisper_device = None
        self._faster_whisper_cpu_threads = None
        self._faster_whisper_model_name = None
        self._torch_thread_count = None
        self.is_running = False
        self.is_recording = False
        self.audio_frames = []
        self._audio_capture_lock = threading.Lock()
        self.sample_rate = 16000  # Whisper expects 16kHz audio
        self.input_sample_rate = self.sample_rate
        self.ptt_raw_input_binding = None
        self.ptt_raw_input_error = None

        # Prompt storage
        self.is_ptt_active = False
        self._ptt_pressed_at = None
        self._ptt_tail_deadline = None
        self._last_ptt_duration_seconds = None
        self.initial_prompt = ""
        self.prompt_tokenizer = None
        self.transcription_queue = queue.Queue()
        self.transcript_event_queue = queue.Queue()
        self._last_voice_activity_state = False

    def start(self):
        """Starts the voice engine loading and monitoring threads."""
        self.is_running = True
        threading.Thread(target=self._initialize_engine, daemon=True).start()

    def _initialize_engine(self):
        print("[INIT] Starting Jester Voice Copilot (VAD ICS Mode)...")
        backend, _ = self._get_recognition_settings()
        try:
            self._ensure_backend(backend)
        except Exception as e:
            self._report_backend_error(backend, e)

        # Start background hardware polling loops
        threading.Thread(
            target=self._transcript_event_worker_loop,
            daemon=True,
        ).start()
        threading.Thread(
            target=self._transcription_worker_loop,
            daemon=True,
        ).start()
        threading.Thread(target=self._ptt_listener_loop, daemon=True).start()
        
        print("\n" + "="*55)
        print(" [READY] Copilot listening with VAD ICS mode.")
        print(" Hold ICS, speak one command, then release to send it.")
        print("="*55 + "\n")

    def update_recognition_settings(
        self,
        backend,
        use_whisper_prompt,
        cpu_inference_threads=None,
    ):
        if backend not in {
            "whisper_small_en",
            "faster_whisper_small_en",
            "faster_whisper_medium_en",
            "sherpa_parakeet_v2_int8",
            "sherpa_onnx_jester_synthetic",
        }:
            raise ValueError(f"Unsupported recognition backend: {backend}")
        if (
            cpu_inference_threads is not None
            and (
                not isinstance(cpu_inference_threads, int)
                or isinstance(cpu_inference_threads, bool)
                or cpu_inference_threads not in {2, 4, 6, 8}
            )
        ):
            raise ValueError(
                "CPU inference threads must be one of 2, 4, 6, or 8."
            )
        with self.recognition_settings_lock:
            self.recognition_backend = backend
            self.use_whisper_prompt = bool(use_whisper_prompt)
            if cpu_inference_threads is not None:
                self.cpu_inference_threads = cpu_inference_threads
        if self.parakeet_backend is not None and cpu_inference_threads is not None:
            self.parakeet_backend.set_cpu_inference_threads(
                cpu_inference_threads
            )
        prompt_state = (
            "with vocabulary prompt"
            if use_whisper_prompt
            and backend in self.WHISPER_BACKENDS
            else "without vocabulary prompt"
            if backend in self.WHISPER_BACKENDS
            else "prompt not applicable"
        )
        self._update_status(
            f"Selected {self._backend_name(backend)}; {prompt_state}.",
            "gray",
        )

    def _update_status(self, message, color="gray"):
        if self.on_status_update is not None:
            self.on_status_update(message, color)

    @staticmethod
    def _backend_name(backend):
        if backend == "sherpa_parakeet_v2_int8":
            return "Parakeet TDT V2 INT8 (experimental)"
        if backend == "sherpa_onnx_jester_synthetic":
            return "Sherpa-ONNX Jester Synthetic (experimental)"
        if backend == "faster_whisper_small_en":
            return "faster-whisper small.en"
        if backend == "faster_whisper_medium_en":
            return "faster-whisper medium.en"
        return "Whisper small.en"

    def _report_backend_error(self, backend, error):
        message = (
            f"[VOICE ERROR] Could not initialize "
            f"{self._backend_name(backend)}: {error}"
        )
        print(message)
        self._update_status(message, "#EF4444")

    def _log_parakeet_status(self, message):
        print(message)
        if " ready on " in message.lower():
            self._update_status(message, "green")

    def _get_recognition_settings(self):
        with self.recognition_settings_lock:
            return self.recognition_backend, self.use_whisper_prompt

    def _ensure_backend(self, backend):
        with self.backend_lock:
            if backend == "whisper_small_en":
                import torch

                if self._torch_thread_count != self.cpu_inference_threads:
                    torch.set_num_threads(self.cpu_inference_threads)
                    self._torch_thread_count = self.cpu_inference_threads
                if self.model is None:
                    if self.faster_whisper_model is not None:
                        import gc

                        self.faster_whisper_model = None
                        self.faster_whisper_device = None
                        self._faster_whisper_cpu_threads = None
                        self._faster_whisper_model_name = None
                        gc.collect()

                    device = "cpu"
                    self._update_status(
                        f"Loading Whisper {self.model_name} on CPU "
                        f"({self.cpu_inference_threads} threads)...",
                        "orange",
                    )
                    self.model = whisper.load_model(
                        self.model_name,
                        device=device,
                    )
                    self.prompt_tokenizer = get_tokenizer(
                        multilingual=self.model.is_multilingual,
                        task="transcribe",
                    )
                    self.initial_prompt = self._load_vocabulary_prompt()
                    print("Whisper model loaded successfully.")
                    self._update_status(
                        f"Whisper {self.model_name} ready.",
                        "green",
                    )
                return

            if backend in self.FASTER_WHISPER_BACKENDS:
                model_name = (
                    "medium.en" if backend == "faster_whisper_medium_en"
                    else self.model_name
                )
                if (
                    self.faster_whisper_model is not None
                    and (
                        self._faster_whisper_cpu_threads != self.cpu_inference_threads
                        or self._faster_whisper_model_name != model_name
                    )
                ):
                    import gc

                    self.faster_whisper_model = None
                    self.faster_whisper_device = None
                    self._faster_whisper_cpu_threads = None
                    self._faster_whisper_model_name = None
                    gc.collect()
                if self.faster_whisper_model is None:
                    import gc
                    from faster_whisper import WhisperModel

                    if self.model is not None:
                        self.model = None
                        gc.collect()

                    self._update_status(
                        f"Loading faster-whisper {model_name} on CPU "
                        f"({self.cpu_inference_threads} threads)...",
                        "orange",
                    )
                    self.faster_whisper_model = WhisperModel(
                        model_name,
                        device="cpu",
                        compute_type="int8",
                        cpu_threads=self.cpu_inference_threads,
                    )
                    self.faster_whisper_device = "cpu"
                    self._faster_whisper_cpu_threads = (
                        self.cpu_inference_threads
                    )
                    self._faster_whisper_model_name = model_name
                    if self.prompt_tokenizer is None:
                        self.prompt_tokenizer = get_tokenizer(
                            multilingual=False,
                            task="transcribe",
                        )
                        self.initial_prompt = self._load_vocabulary_prompt()
                    self._update_status(
                        f"faster-whisper {model_name} ready on "
                        f"{self.faster_whisper_device}.",
                        "green",
                    )
                return

            if backend == "sherpa_parakeet_v2_int8":
                if self.sherpa_parakeet_backend is None:
                    from sherpa_parakeet_backend import SherpaParakeetBackend

                    self.sherpa_parakeet_backend = SherpaParakeetBackend(
                        on_log=self._log_parakeet_status,
                        cpu_inference_threads=self.cpu_inference_threads,
                    )
                else:
                    self.sherpa_parakeet_backend.set_cpu_inference_threads(
                        self.cpu_inference_threads
                    )
                self._update_status("Loading experimental Parakeet TDT V2 INT8...", "orange")
                self.sherpa_parakeet_backend.start()
                self._update_status("Experimental Parakeet TDT V2 INT8 ready on CPU.", "green")
                return

            if backend == "sherpa_onnx_jester_synthetic":
                if (
                    self.sherpa_backend is None
                    or not self.sherpa_backend.experimental
                    or not self.sherpa_backend.synthetic
                ):
                    from sherpa_onnx_backend import SherpaOnnxBackend

                    self.sherpa_backend = None
                    self.sherpa_backend = SherpaOnnxBackend(
                        on_log=self._log_parakeet_status,
                        cpu_inference_threads=self.cpu_inference_threads,
                        experimental=True,
                        synthetic=True,
                    )
                else:
                    self.sherpa_backend.set_cpu_inference_threads(
                        self.cpu_inference_threads
                    )
                name = self._backend_name(backend)
                self._update_status(f"Loading {name}...", "orange")
                self.sherpa_backend.start()
                self._update_status(f"{name} ready on CPU.", "green")
                return

            raise ValueError(f"Unsupported recognition backend: {backend}")

    def _load_vocabulary_prompt(self) -> str:
        """Loads prioritized terms within Whisper's prompt-token budget."""
        try:
            if self.vocab_path.exists():
                with open(self.vocab_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        vocab_list = data
                    elif isinstance(data, dict):
                        vocab_list = []
                        for key in (
                            "domain_terms",
                            "confusable_phrases",
                            "combat_terms",
                            "commands",
                            "aviation_context",
                            "vocabulary",
                            "terms",
                        ):
                            section = data.get(key, [])
                            if isinstance(section, str):
                                vocab_list.extend(term.strip() for term in section.split(",") if term.strip())
                            elif isinstance(section, list):
                                vocab_list.extend(section)
                    else:
                        vocab_list = []

                    if vocab_list:
                        terms = list(dict.fromkeys(
                            term.strip().rstrip(".,;")
                            for term in vocab_list
                            if isinstance(term, str) and term.strip().rstrip(".,;")
                        ))
                        prompt = self._fit_prompt_terms(
                            terms,
                            self.MAX_STATIC_PROMPT_TOKENS,
                        )
                        print(
                            f"[VOICE] Loaded prioritized Whisper vocabulary "
                            f"({len(self.prompt_tokenizer.encode(prompt))} prompt tokens)."
                        )
                        return prompt
        except Exception as e:
            print(f"[VOICE ERROR] Could not parse vocabulary.json: {e}")
        return self._fit_prompt_terms(
            [
                "STT; P-STT; TWS; BVR; RWS; TID; TLD; WCS; NAVGRID; TACAN",
                "Track While Scan",
                "Break Lock/Brake Lock; Break Radar Lock/Brake Radar Lock",
                "TID/TLD Range",
                "Target Ahead/Enemy Target Ahead/Friendly Target Ahead",
                "Hot RWS/Hot R W S",
            ],
            self.MAX_STATIC_PROMPT_TOKENS,
        )

    def _fit_prompt_terms(self, terms, max_tokens):
        prompt = "DCS F-14:"
        for term in terms:
            candidate = f"{prompt} {term.rstrip('.,;')};"
            if len(self.prompt_tokenizer.encode(candidate)) > max_tokens:
                continue
            prompt = candidate
        return prompt

    def _get_transcription_prompt(self):
        terms = []
        if self.get_menu_vocabulary is not None:
            terms = self.get_menu_vocabulary()
        if not terms:
            return self.initial_prompt

        prompt = self.initial_prompt
        for term in terms:
            candidate = f"{prompt} {term.rstrip('.,;')};"
            if len(self.prompt_tokenizer.encode(candidate)) > self.MAX_PROMPT_TOKENS:
                continue
            prompt = candidate
        return prompt

    def _get_retry_prompt(self, prompt, terms):
        if self.prompt_tokenizer is None:
            return prompt
        prompt = prompt or "DCS F-14:"
        for term in terms:
            candidate = f"{prompt} {term.rstrip('.,;')};"
            if (
                len(self.prompt_tokenizer.encode(candidate))
                > self.MAX_PROMPT_TOKENS
            ):
                continue
            prompt = candidate
        return prompt

    def retranscribe_audio(self, audio_samples, domain, transcript):
        backend, use_whisper_prompt = self._get_recognition_settings()
        if backend in {
            "sherpa_parakeet_v2_int8",
            "sherpa_onnx_jester_synthetic",
        }:
            self._update_status(
                "Category retry is unavailable for this ASR backend.",
                "orange",
            )
            return None
        if not use_whisper_prompt:
            self._update_status(
                "Category retry skipped because Whisper vocabulary hints are disabled.",
                "orange",
            )
            return None

        started_at = time.perf_counter()
        with self.recognition_inference_lock:
            self._ensure_backend(backend)
            retry_vocabulary = getattr(
                self,
                "get_retry_vocabulary",
                None,
            )
            terms = (
                retry_vocabulary(transcript, domain)
                if retry_vocabulary is not None
                else []
            )
            prompt = self.initial_prompt
            hotwords = None
            if backend in self.FASTER_WHISPER_BACKENDS:
                hotwords = (
                    " ; ".join(terms[:self.MAX_RETRY_HOTWORDS]) or None
                )
            else:
                prompt = self._get_retry_prompt(prompt, terms)

            text, inference_device = self._transcribe_once(
                np.asarray(audio_samples, dtype=np.float32),
                backend,
                prompt,
                hotwords,
                ensure_backend=False,
            )
        return {
            "transcript": text,
            "domain": domain,
            "hotwords": hotwords,
            "prompt": prompt,
            "inference_device": inference_device,
            "duration_seconds": round(time.perf_counter() - started_at, 3),
        }

    def _transcribe_once(
        self,
        audio_np,
        backend,
        prompt_text,
        hotwords=None,
        ensure_backend=True,
    ):
        with self.recognition_inference_lock:
            if ensure_backend:
                self._ensure_backend(backend)
            if backend in self.FASTER_WHISPER_BACKENDS:
                kwargs = {
                    "language": "en",
                    "beam_size": 1,
                    "vad_filter": True,
                    "condition_on_previous_text": False,
                    "initial_prompt": prompt_text,
                    "temperature": 0.0,
                    "no_speech_threshold": 0.6,
                    "compression_ratio_threshold": 2.4,
                    "log_prob_threshold": -1.0,
                    "hallucination_silence_threshold": 0.3,
                }
                if hotwords:
                    kwargs["hotwords"] = hotwords
                segments, _ = self.faster_whisper_model.transcribe(
                    audio_np,
                    **kwargs,
                )
                text = "".join(
                    segment.text for segment in segments
                ).strip()
                return text, self.faster_whisper_device
            if backend == "whisper_small_en":
                result = self.model.transcribe(
                    audio_np,
                    language="en",
                    beam_size=1,
                    condition_on_previous_text=False,
                    initial_prompt=prompt_text,
                    temperature=0.0,
                    no_speech_threshold=0.6,
                    compression_ratio_threshold=2.4,
                    logprob_threshold=-1.0,
                    fp16=False,
                )
                return result.get("text", "").strip(), str(self.model.device)

            if backend == "sherpa_parakeet_v2_int8":
                text = self.sherpa_parakeet_backend.transcribe(
                    audio_np, self.sample_rate
                )
                return text, self.sherpa_parakeet_backend.device

            if backend == "sherpa_onnx_jester_synthetic":
                context_terms = (
                    self.get_menu_vocabulary()
                    if self.get_menu_vocabulary is not None
                    else []
                )
                text = self.sherpa_backend.transcribe(
                    audio_np,
                    self.sample_rate,
                    context_terms,
                )
                return text.strip(), self.sherpa_backend.device

            raise ValueError(f"Unsupported recognition backend: {backend}")

    def _audio_callback(self, indata, frames, time_info, status):
        """Sounddevice callback to continuously capture microphone frames when recording."""
        with self._audio_capture_lock:
            if not self.is_recording:
                return
            gain = 10 ** (self.microphone_boost_db / 20)
            audio = (
                indata
                if gain == 1
                else np.clip(indata * gain, -1.0, 1.0)
            )
            if self.input_sample_rate != self.sample_rate:
                from scipy.signal import resample_poly

                divisor = math.gcd(
                    self.input_sample_rate,
                    self.sample_rate,
                )
                audio = resample_poly(
                    audio[:, 0],
                    self.sample_rate // divisor,
                    self.input_sample_rate // divisor,
                ).reshape(-1, 1)
            self.audio_frames.append(audio.copy())

    def set_microphone_boost_db(self, boost_db):
        if (
            not isinstance(boost_db, int)
            or isinstance(boost_db, bool)
            or not 0 <= boost_db <= 20
        ):
            raise ValueError("Microphone boost must be an integer from 0 to 20 dB.")
        self.microphone_boost_db = boost_db

    def set_microphone_device(self, device_index, device_name, host_api_name):
        if (
            device_index is not None
            and (
                not isinstance(device_index, int)
                or isinstance(device_index, bool)
                or device_index < 0
            )
        ):
            raise ValueError(
                "Microphone device index must be a nonnegative integer or None."
            )
        self.microphone_device_index = device_index
        self.microphone_device_name = device_name
        self.microphone_device_host_api = host_api_name
        self._microphone_change_event.set()

    def _ptt_listener_loop(self):
        """Polls HOTAS PTT and dispatches one audio chunk per press/release."""
        chunk_check_interval = 0.05

        while self.is_running:
            try:
                self._run_audio_input_loop(chunk_check_interval)
            except (OSError, sd.PortAudioError) as error:
                device = (
                    "system default"
                    if self.microphone_device_index is None
                    else (
                        f"device {self.microphone_device_index}"
                        if not self.microphone_device_name
                        else (
                            f"'{self.microphone_device_name}' via "
                            f"{self.microphone_device_host_api} "
                            f"(current index {self.microphone_device_index})"
                        )
                    )
                )
                message = (
                    f"[AUDIO ERROR] Could not use microphone input on {device}. "
                    "Waiting for it to reconnect or for another microphone "
                    f"to be selected. Details: {error}"
                )
                if message != self._microphone_error:
                    self._microphone_error = message
                    print(message)
                    self._update_status(message, "#EF4444")
                self._reset_audio_capture()

            if self.is_running:
                self._microphone_change_event.wait(1.0)
                self._microphone_change_event.clear()

    def _run_audio_input_loop(self, chunk_check_interval):
        self._microphone_change_event.clear()
        self._resolve_microphone_device()
        with self._open_microphone_stream() as stream:
            if self._microphone_error is not None:
                self._microphone_error = None
                self._update_status("Microphone input connected.", "gray")
            stream_device_index = self.microphone_device_index
            next_device_check = time.monotonic() + 1.0
            while self.is_running:
                if self._microphone_change_event.is_set():
                    self._reset_audio_capture()
                    break
                if not stream.active:
                    raise OSError("Microphone stream stopped unexpectedly.")
                if time.monotonic() >= next_device_check:
                    if self.microphone_device_name and self.microphone_device_host_api:
                        self._resolve_microphone_device()
                        if self.microphone_device_index != stream_device_index:
                            self._reset_audio_capture()
                            break
                    next_device_check = time.monotonic() + 1.0

                active_binding = self.get_active_binding()
                is_currently_pressed = self._check_binding_pressed(active_binding)
                self._handle_ptt_state(is_currently_pressed, time.perf_counter())

                self._microphone_change_event.wait(chunk_check_interval)

    def _handle_ptt_state(self, is_pressed, now):
        if is_pressed and not self.is_ptt_active:
            if self._ptt_tail_deadline is not None:
                self._finish_audio_capture()
            self.is_ptt_active = True
            self._ptt_pressed_at = now
            with self._audio_capture_lock:
                self.audio_frames = []
                self.is_recording = True
            self._notify_voice_activity()
            self.on_transcription("[Voice] ICS Active: Listening...")
        elif not is_pressed and self.is_ptt_active:
            self.is_ptt_active = False
            if self._ptt_pressed_at is not None:
                self._last_ptt_duration_seconds = now - self._ptt_pressed_at
            self._ptt_pressed_at = None
            backend, _ = self._get_recognition_settings()
            if backend in self.FASTER_WHISPER_BACKENDS or backend == "sherpa_parakeet_v2_int8":
                self.on_transcription("[Voice] ICS Released.")
                self._finish_audio_capture()
            else:
                self._ptt_tail_deadline = now + self.PTT_RELEASE_TAIL_SECONDS
                self.on_transcription(
                    "[Voice] ICS Released. Recording "
                    f"{self.PTT_RELEASE_TAIL_SECONDS:g}-second microphone tail..."
                )
        elif (
            not is_pressed
            and self._ptt_tail_deadline is not None
            and now >= self._ptt_tail_deadline
        ):
            self._finish_audio_capture()

    def _finish_audio_capture(self):
        self._ptt_tail_deadline = None
        with self._audio_capture_lock:
            self.is_recording = False
            frames = self.audio_frames
            self.audio_frames = []
        if frames:
            self._enqueue_transcription(np.concatenate(frames, axis=0).flatten())
        self._notify_voice_activity()

    def _reset_audio_capture(self):
        self.is_ptt_active = False
        self._ptt_pressed_at = None
        self._ptt_tail_deadline = None
        with self._audio_capture_lock:
            self.is_recording = False
            self.audio_frames = []
        self._notify_voice_activity()

    @contextmanager
    def _open_microphone_stream(self):
        if self.microphone_device_name and self.microphone_device_host_api:
            devices = sd.query_devices()
            host_apis = sd.query_hostapis()
            aliases = get_input_device_aliases(
                devices,
                host_apis,
                self.microphone_device_name,
                self.microphone_device_host_api,
            )
        else:
            aliases = [
                (
                    self.microphone_device_index,
                    {},
                    self.microphone_device_host_api or "default",
                )
            ]

        if not aliases:
            raise OSError(
                f"No input aliases are available for "
                f"'{self.microphone_device_name}'."
            )

        failures = []
        for index, _device, host_api_name in aliases:
            try:
                sample_rate = self._select_input_sample_rate(index)
                stream = sd.InputStream(
                    samplerate=sample_rate,
                    channels=1,
                    device=index,
                    callback=self._audio_callback,
                )
                stream.__enter__()
            except (OSError, sd.PortAudioError) as error:
                failures.append(f"{host_api_name} index {index}: {error}")
                if len(failures) < len(aliases):
                    print(
                        f"[AUDIO] Could not open '{self.microphone_device_name}' "
                        f"via {host_api_name} (index {index}); trying another "
                        f"backend for the same microphone."
                    )
                continue

            self.microphone_device_index = index
            self.input_sample_rate = sample_rate
            if host_api_name.casefold() != (
                self.microphone_device_host_api or ""
            ).casefold():
                print(
                    f"[AUDIO] Opened '{self.microphone_device_name}' via "
                    f"{host_api_name} (index {index}) after "
                    f"{self.microphone_device_host_api} failed."
                )
            try:
                yield stream
            finally:
                stream.__exit__(None, None, None)
            return

        raise OSError(
            "Could not open the selected microphone using any available "
            "backend alias. " + " | ".join(failures)
        )

    def _resolve_microphone_device(self):
        if not self.microphone_device_name or not self.microphone_device_host_api:
            return

        devices = sd.query_devices()
        host_apis = sd.query_hostapis()
        device_index = resolve_input_device_index(
            devices,
            host_apis,
            self.microphone_device_name,
            self.microphone_device_host_api,
        )
        if device_index is None:
            raise OSError(
                f"Selected microphone '{self.microphone_device_name}' via "
                f"{self.microphone_device_host_api} is not available."
            )
        if device_index != self.microphone_device_index:
            print(
                "[AUDIO] Re-resolved selected microphone "
                f"'{self.microphone_device_name}' via "
                f"{self.microphone_device_host_api} to current PortAudio "
                f"index {device_index} (previous index "
                f"{self.microphone_device_index})."
            )
        self.microphone_device_index = device_index

    def _select_input_sample_rate(self, device_index=None):
        if device_index is None:
            device_index = self.microphone_device_index
        try:
            sd.check_input_settings(
                device=device_index,
                channels=1,
                samplerate=self.sample_rate,
            )
            return self.sample_rate
        except sd.PortAudioError as error:
            device_info = sd.query_devices(
                device=device_index,
                kind="input",
            )
            default_sample_rate = int(
                round(device_info["default_samplerate"])
            )
            if default_sample_rate == self.sample_rate:
                raise error
            sd.check_input_settings(
                device=device_index,
                channels=1,
                samplerate=default_sample_rate,
            )
            print(
                f"[AUDIO] Microphone does not support {self.sample_rate} Hz; "
                f"capturing at {default_sample_rate} Hz and resampling."
            )
            return default_sample_rate

    def _check_binding_pressed(self, binding_str: str) -> bool:
        """Evaluates whether the user's active PTT binding is currently triggered."""
        if not binding_str:
            return False

        binding_str = binding_str.strip()
        lowered_binding = binding_str.casefold()
        if (
            lowered_binding == "timeout"
            or lowered_binding.startswith(("listening", "input error:"))
        ):
            return False

        if binding_str != self.ptt_raw_input_binding:
            self.ptt_raw_input_binding = binding_str
            self.ptt_raw_input_error = None

        if binding_str.startswith("Key_"):
            self._report_input_error(
                "Keyboard PTT input is disabled. Bind a HOTAS button instead."
            )
            return False

        try:
            device_name, button = self._ptt_binding_parts(binding_str)
            return get_raw_input_listener().is_button_pressed(
                device_name,
                button,
            )
        except ValueError as error:
            self._report_input_error(str(error))
        except RawInputError as error:
            self._report_input_error(str(error))

        return False

    @staticmethod
    def _ptt_binding_parts(binding_str):
        try:
            device_name, button = binding_str.rsplit(" - button ", 1)
            if not device_name or not button.isdecimal():
                raise ValueError
            return device_name, int(button)
        except ValueError as error:
            raise ValueError(
                "This controller binding needs to be rebound using Click to Bind."
            ) from error

    def _report_input_error(self, detail):
        if detail == self.ptt_raw_input_error:
            return
        self.ptt_raw_input_error = detail
        message = f"[INPUT ERROR] {detail}"
        print(message)
        self._update_status(message, "#EF4444")

    def _enqueue_transcription(self, audio_np):
        self.transcription_queue.put(
            (np.array(audio_np, dtype=np.float32, copy=True), time.perf_counter())
        )
        self._notify_voice_activity()

    def _notify_voice_activity(self):
        is_active = (
            self.is_ptt_active
            or self.is_recording
            or self.transcription_queue.unfinished_tasks > 0
            or self.transcript_event_queue.unfinished_tasks > 0
        )
        if is_active == self._last_voice_activity_state:
            return
        self._last_voice_activity_state = is_active
        if self.on_voice_activity is not None:
            self.on_voice_activity(is_active)

    def _transcription_worker_loop(self):
        while self.is_running or not self.transcription_queue.empty():
            try:
                audio_np, queued_at = self.transcription_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                self._transcribe_audio(audio_np, queued_at)
            finally:
                self.transcription_queue.task_done()
                self._notify_voice_activity()
        self.transcript_event_queue.put(None)

    def _transcript_event_worker_loop(self):
        while True:
            event = self.transcript_event_queue.get()
            if event is None:
                self.transcript_event_queue.task_done()
                return

            message, audio_samples, queued_at, metadata = event
            dispatch_wait = time.perf_counter() - queued_at
            try:
                if dispatch_wait >= 1.0:
                    self.on_transcription(
                        f"[VOICE PERF] Transcript dispatch waited "
                        f"{dispatch_wait:.2f}s."
                    )
                if metadata is None:
                    self.on_transcription(message, audio_samples)
                else:
                    self.on_transcription(
                        message,
                        audio_samples,
                        metadata,
                    )
            except Exception as error:
                print(f"[VOICE ERROR] Could not dispatch transcript: {error}")
            finally:
                self.transcript_event_queue.task_done()
                self._notify_voice_activity()

    def _queue_transcript_event(
        self,
        message,
        audio_samples=None,
        metadata=None,
    ):
        self.transcript_event_queue.put(
            (message, audio_samples, time.perf_counter(), metadata)
        )

    def _transcribe_audio(self, audio_np, queued_at):
        """Runs the selected recognizer and dispatches its labeled result."""
        backend, use_whisper_prompt = self._get_recognition_settings()
        started_at = time.perf_counter()
        metadata = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "backend_id": backend,
            "backend_name": self._backend_name(backend),
            "model": (
                "sherpa-onnx/nemo-parakeet-tdt-0.6b-v2-int8"
                if backend == "sherpa_parakeet_v2_int8"
                else "sherpa-onnx/jester-synthetic-experimental"
                if backend == "sherpa_onnx_jester_synthetic"
                else "medium.en"
                if backend == "faster_whisper_medium_en"
                else self.model_name
            ),
            "whisper_prompt_enabled": (
                use_whisper_prompt
                if backend in self.WHISPER_BACKENDS
                else None
            ),
            "whisper_prompt": None,
            "sample_rate": self.sample_rate,
            "audio_duration_seconds": round(
                len(audio_np) / self.sample_rate,
                3,
            ),
            "inference_device": None,
            "cpu_inference_threads": self.cpu_inference_threads,
            "queue_wait_seconds": round(started_at - queued_at, 3),
            "ptt_duration_seconds": round(
                getattr(self, "_last_ptt_duration_seconds", None) or 0.0,
                3,
            ),
        }
        prompt_text = None
        try:
            if audio_np.dtype != np.float32:
                audio_np = audio_np.astype(np.float32)

            # Skip tiny noise bursts (< 0.3s)
            if len(audio_np) < int(self.sample_rate * 0.3):
                metadata.update(
                    {
                        "transcription_status": "skipped",
                        "transcription_duration_seconds": 0.0,
                        "transcript": "",
                        "result_category": "audio_too_short",
                    }
                )
                self._queue_transcript_event(
                    "[Jester Voice] Audio chunk was too short to transcribe.",
                    audio_np,
                    metadata,
                )
                return

            audio_rms = float(np.sqrt(np.mean(np.square(audio_np))))
            metadata["audio_rms"] = round(audio_rms, 6)
            if audio_rms < self.SILENCE_RMS_THRESHOLD:
                metadata.update(
                    {
                        "transcription_status": "skipped",
                        "transcription_duration_seconds": 0.0,
                        "transcript": "",
                        "result_category": "audio_silent",
                    }
                )
                self._queue_transcript_event(
                    "[Jester Voice] No speech detected in audio.",
                    audio_np,
                    metadata,
                )
                return

            with self.recognition_inference_lock:
                self._ensure_backend(backend)
                prompt_text = (
                    self._get_transcription_prompt()
                    if use_whisper_prompt and backend in self.WHISPER_BACKENDS
                    else None
                )
                text, metadata["inference_device"] = self._transcribe_once(
                    audio_np,
                    backend,
                    prompt_text,
                    ensure_backend=False,
                )

            duration = time.perf_counter() - started_at
            metadata.update(
                {
                    "transcription_status": "ok",
                    "transcription_duration_seconds": round(duration, 3),
                    "whisper_prompt": prompt_text,
                    "transcript": text,
                    "result_category": (
                        "transcribed" if text else "empty_transcript"
                    ),
                }
            )
            self._queue_transcript_event(
                f"[VOICE PERF] Transcription took "
                f"{duration:.2f}s "
                f"(queue wait {started_at - queued_at:.2f}s, "
                f"PTT {metadata['ptt_duration_seconds']:.2f}s, "
                f"audio {metadata['audio_duration_seconds']:.2f}s, "
                f"RMS {metadata.get('audio_rms', 0.0):.6f})."
            )

            if text:
                self._queue_transcript_event(
                    f'[Jester Voice] You said: "{text}"',
                    audio_np,
                    metadata,
                )
            else:
                self._queue_transcript_event(
                    "[Jester Voice] No speech recognized.",
                    audio_np,
                    metadata,
                )
        except Exception as e:
            metadata.update(
                {
                    "transcription_status": "error",
                    "transcription_duration_seconds": round(
                        time.perf_counter() - started_at,
                        3,
                    ),
                    "whisper_prompt": prompt_text,
                    "transcript": "",
                    "result_category": "transcription_error",
                    "transcription_error": f"{type(e).__name__}: {e}",
                }
            )
            self._queue_transcript_event(
                f"[Voice Error] {self._backend_name(backend)} "
                f"transcription failed: {e}",
                audio_np,
                metadata,
            )

    def stop(self):
        self.is_running = False
        if self.parakeet_backend is not None:
            self.parakeet_backend.stop()