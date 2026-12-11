import sys
import json
import tempfile
import unittest
from pathlib import Path
from queue import Queue
from threading import RLock
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from whisper.tokenizer import get_tokenizer

from jester_voice import JesterVoiceEngine


class FasterWhisperBackendTests(unittest.TestCase):
    def _make_engine(self):
        engine = JesterVoiceEngine.__new__(JesterVoiceEngine)
        engine.backend_lock = RLock()
        engine.recognition_settings_lock = RLock()
        engine.recognition_inference_lock = RLock()
        engine.recognition_backend = "faster_whisper_small_en"
        engine.use_whisper_prompt = True
        engine.cpu_inference_threads = 4
        engine.model_name = "small.en"
        engine.model = None
        engine.faster_whisper_model = None
        engine.faster_whisper_device = None
        engine._faster_whisper_cpu_threads = None
        engine._faster_whisper_model_name = None
        engine._torch_thread_count = None
        engine.parakeet_backend = None
        engine.sherpa_backend = None
        engine.prompt_tokenizer = object()
        engine.initial_prompt = "DCS F-14: TID"
        engine.sample_rate = 16000
        engine.transcript_event_queue = Queue()
        engine.transcription_queue = Queue()
        engine._update_status = lambda *_args: None
        engine._get_transcription_prompt = lambda: "DCS F-14: TID"
        engine.get_retry_vocabulary = (
            lambda _transcript, _domain: ["radar", "target size small"]
        )
        engine._queue_transcript_event = (
            lambda message, audio_samples=None, metadata=None:
            engine.transcript_event_queue.put(
                (message, audio_samples, metadata)
            )
        )
        return engine

    def test_static_prompt_keeps_hot_rws_within_token_budget(self):
        engine = self._make_engine()
        engine.vocab_path = Path(__file__).with_name("vocabulary.json")
        engine.prompt_tokenizer = get_tokenizer(
            multilingual=False,
            task="transcribe",
        )

        prompt = engine._load_vocabulary_prompt()

        self.assertIn("Hot RWS", prompt)
        self.assertLessEqual(
            len(engine.prompt_tokenizer.encode(prompt)),
            engine.MAX_STATIC_PROMPT_TOKENS,
        )

    def test_faster_whisper_always_uses_cpu_int8(self):
        engine = self._make_engine()
        model_calls = []

        class FakeWhisperModel:
            def __init__(self, *args, **kwargs):
                model_calls.append((args, kwargs))

        fake_module = ModuleType("faster_whisper")
        fake_module.WhisperModel = FakeWhisperModel
        fake_ctranslate2 = ModuleType("ctranslate2")
        fake_ctranslate2.get_cuda_device_count = lambda: self.fail(
            "CPU-only faster-whisper must not query CUDA."
        )
        with patch.dict(
            sys.modules,
            {
                "faster_whisper": fake_module,
                "ctranslate2": fake_ctranslate2,
            },
        ):
            engine._ensure_backend("faster_whisper_small_en")

        self.assertEqual(model_calls[0][0], ("small.en",))
        self.assertEqual(
            model_calls[0][1],
            {
                "device": "cpu",
                "compute_type": "int8",
                "cpu_threads": 4,
            },
        )
        self.assertEqual(engine.faster_whisper_device, "cpu")

    def test_model_uses_int8_and_cpu_thread_limit_without_cuda(self):
        engine = self._make_engine()
        model_calls = []

        class FakeWhisperModel:
            def __init__(self, *args, **kwargs):
                model_calls.append((args, kwargs))

        fake_module = ModuleType("faster_whisper")
        fake_module.WhisperModel = FakeWhisperModel
        fake_ctranslate2 = ModuleType("ctranslate2")
        fake_ctranslate2.get_cuda_device_count = lambda: 0
        with (
            patch.dict(
                sys.modules,
                {
                    "faster_whisper": fake_module,
                    "ctranslate2": fake_ctranslate2,
                },
            ),
        ):
            engine._ensure_backend("faster_whisper_small_en")

        self.assertEqual(
            model_calls[0][1],
            {
                "device": "cpu",
                "compute_type": "int8",
                "cpu_threads": 4,
            },
        )
        self.assertEqual(engine.faster_whisper_device, "cpu")

    def test_faster_whisper_reloads_with_updated_thread_limit(self):
        engine = self._make_engine()
        model_calls = []

        class FakeWhisperModel:
            def __init__(self, *args, **kwargs):
                model_calls.append((args, kwargs))

        fake_module = ModuleType("faster_whisper")
        fake_module.WhisperModel = FakeWhisperModel
        fake_ctranslate2 = ModuleType("ctranslate2")
        fake_ctranslate2.get_cuda_device_count = lambda: 0
        with patch.dict(
            sys.modules,
            {
                "faster_whisper": fake_module,
                "ctranslate2": fake_ctranslate2,
            },
        ):
            engine._ensure_backend("faster_whisper_small_en")
            engine.cpu_inference_threads = 6
            engine._ensure_backend("faster_whisper_small_en")

        self.assertEqual(
            [call[1]["cpu_threads"] for call in model_calls],
            [4, 6],
        )

    def test_switching_model_reloads_correct_cpu_model(self):
        engine = self._make_engine()
        calls = []

        class FakeWhisperModel:
            def __init__(self, model, **kwargs):
                calls.append((model, kwargs))

        fake_module = ModuleType("faster_whisper")
        fake_module.WhisperModel = FakeWhisperModel
        with patch.dict(sys.modules, {"faster_whisper": fake_module}):
            engine._ensure_backend("faster_whisper_small_en")
            engine._ensure_backend("faster_whisper_medium_en")
            engine._ensure_backend("faster_whisper_medium_en")
            engine._ensure_backend("faster_whisper_small_en")

        self.assertEqual([model for model, _ in calls], ["small.en", "medium.en", "small.en"])
        self.assertTrue(all(kwargs == {
            "device": "cpu", "compute_type": "int8", "cpu_threads": 4
        } for _, kwargs in calls))

    def test_medium_transcription_and_retry_use_faster_whisper(self):
        engine = self._make_engine()
        engine.update_recognition_settings("faster_whisper_medium_en", True)
        engine._ensure_backend = lambda _backend: None
        calls = []
        engine.faster_whisper_model = SimpleNamespace(
            transcribe=lambda *args, **kwargs: calls.append(kwargs)
            or (iter([SimpleNamespace(text=" radar")]), None)
        )
        engine.faster_whisper_device = "cpu"
        audio = np.full(16000, 0.1, dtype=np.float32)

        engine._transcribe_audio(audio, 0.0)
        engine.transcript_event_queue.get_nowait()
        event = engine.transcript_event_queue.get_nowait()
        self.assertEqual(event[2]["model"], "medium.en")
        self.assertEqual(event[2]["whisper_prompt"], "DCS F-14: TID")
        result = engine.retranscribe_audio(audio, "radar", "reader")
        self.assertEqual(result["transcript"], "radar")
        self.assertEqual(calls[-1]["hotwords"], "radar ; target size small")

    def test_medium_selection_restores_from_config_and_gui(self):
        import main
        from app_gui import F14JesterGUI

        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_text(json.dumps({
                "recognition_backend": "faster_whisper_medium_en",
                "faster_whisper_cuda_migration_done": True,
            }), encoding="utf-8")
            app = SimpleNamespace(entry_ics=Mock())
            with patch.object(main, "CONFIG_FILE", config):
                main.JesterAssistantApp.load_ics_config(app)
            self.assertEqual(app.recognition_backend, "faster_whisper_medium_en")

        label = "faster-whisper medium.en (CPU)"
        gui = SimpleNamespace(
            recognition_backend_labels={"faster_whisper_medium_en": label},
            recognition_backend_menu=Mock(),
            faster_whisper_switch=Mock(),
            whisper_prompt_switch=Mock(),
            ollama_cpu_only_switch=Mock(),
            start_ollama_switch=Mock(),
            download_ollama_model_switch=Mock(),
            cpu_inference_threads_menu=Mock(),
            ollama_cpu_threads_menu=Mock(),
            ollama_llm_fallback_switch=Mock(),
            training_recordings_switch=Mock(),
            _notify_recognition_settings_changed=Mock(),
        )
        F14JesterGUI.set_recognition_settings(
            gui, "faster_whisper_medium_en", True, True, False, False
        )
        gui.recognition_backend_menu.set.assert_called_once_with(label)
        gui.whisper_prompt_switch.configure.assert_called_with(state="normal")
        gui.faster_whisper_switch.configure.assert_called_with(state="disabled")
        gui.recognition_backend_menu.get.return_value = label
        self.assertEqual(
            F14JesterGUI._selected_recognition_backend(gui),
            "faster_whisper_medium_en",
        )
        F14JesterGUI._recognition_backend_changed(gui, label)
        gui.whisper_prompt_switch.configure.assert_called_with(state="normal")
        gui._notify_recognition_settings_changed.assert_called_once_with()

    def test_transcription_consumes_segments_and_passes_prompt(self):
        engine = self._make_engine()
        calls = []
        engine._ensure_backend = lambda _backend: None
        engine.faster_whisper_model = SimpleNamespace(
            transcribe=lambda *args, **kwargs: calls.append((args, kwargs))
            or (
                iter(
                    [
                        SimpleNamespace(text=" TID"),
                        SimpleNamespace(text=" range 50"),
                    ]
                ),
                object(),
            )
        )
        engine.faster_whisper_device = "cpu"
        audio = (
            0.05
            * np.sin(
                np.linspace(0, 2 * np.pi * 220, 16000, dtype=np.float32)
            )
        ).astype(np.float32)

        engine._transcribe_audio(audio, 0.0)

        engine.transcript_event_queue.get_nowait()
        transcript_event = engine.transcript_event_queue.get_nowait()
        self.assertIn("TID range 50", transcript_event[0])
        self.assertEqual(transcript_event[2]["inference_device"], "cpu")
        self.assertEqual(
            transcript_event[2]["backend_id"],
            "faster_whisper_small_en",
        )
        self.assertEqual(
            transcript_event[2]["whisper_prompt"],
            "DCS F-14: TID",
        )
        self.assertEqual(
            calls[0][1],
            {
                "language": "en",
                "beam_size": 1,
                "vad_filter": True,
                "condition_on_previous_text": False,
                "initial_prompt": "DCS F-14: TID",
                "temperature": 0.0,
                "no_speech_threshold": 0.6,
                "compression_ratio_threshold": 2.4,
                "log_prob_threshold": -1.0,
                "hallucination_silence_threshold": 0.3,
            },
        )

    def test_synthetic_sherpa_model_is_reused(self):
        engine = self._make_engine()
        created = []

        class FakeSherpa:
            def __init__(self, *, on_log, cpu_inference_threads, experimental, synthetic):
                self.experimental = experimental
                self.synthetic = synthetic
                self.start = unittest.mock.Mock()
                self.set_cpu_inference_threads = unittest.mock.Mock()
                created.append(self)

        with patch("sherpa_onnx_backend.SherpaOnnxBackend", FakeSherpa):
            engine._ensure_backend("sherpa_onnx_jester_synthetic")
            engine._ensure_backend("sherpa_onnx_jester_synthetic")

        self.assertEqual(
            [(model.experimental, model.synthetic) for model in created],
            [(True, True)],
        )
        self.assertEqual(created[0].start.call_count, 2)
        created[0].set_cpu_inference_threads.assert_called_once_with(4)

    def test_removed_sherpa_backends_are_rejected(self):
        engine = self._make_engine()
        for backend in (
            "sherpa_onnx_sense_voice",
            "sherpa_onnx_jester_experimental",
        ):
            with self.subTest(backend=backend):
                with self.assertRaisesRegex(ValueError, "Unsupported recognition backend"):
                    engine.update_recognition_settings(backend, True)
                with self.assertRaisesRegex(ValueError, "Unsupported recognition backend"):
                    engine._ensure_backend(backend)

    def test_synthetic_transcription_uses_menu_context_and_labels_model(self):
        engine = self._make_engine()
        engine.update_recognition_settings("sherpa_onnx_jester_synthetic", True)
        engine._ensure_backend = lambda _backend: None
        engine._get_transcription_prompt = lambda: self.fail(
            "Sherpa must not build a Whisper prompt."
        )
        engine.get_menu_vocabulary = lambda: ["Radar"]
        transcribe = unittest.mock.Mock(return_value="TID RANGE FIFTY")
        engine.sherpa_backend = SimpleNamespace(transcribe=transcribe, device="cpu")
        engine._transcribe_audio(np.full(16000, 0.1, dtype=np.float32), 0.0)

        engine.transcript_event_queue.get_nowait()
        event = engine.transcript_event_queue.get_nowait()
        self.assertEqual(event[2]["backend_id"], "sherpa_onnx_jester_synthetic")
        self.assertEqual(event[2]["model"], "sherpa-onnx/jester-synthetic-experimental")
        self.assertIsNone(event[2]["whisper_prompt"])
        self.assertIsNone(event[2]["whisper_prompt_enabled"])
        self.assertEqual(transcribe.call_args.args[1:], (16000, ["Radar"]))
        self.assertIsNone(engine.retranscribe_audio(np.ones(16000), "radar", "TID"))

    def test_retry_uses_category_hotwords_with_faster_whisper(self):
        engine = self._make_engine()
        calls = []
        engine._ensure_backend = lambda _backend: None
        engine.faster_whisper_device = "cpu"
        engine.faster_whisper_model = SimpleNamespace(
            transcribe=lambda *args, **kwargs: calls.append((args, kwargs))
            or (
                iter([SimpleNamespace(text=" target size small")]),
                object(),
            )
        )
        audio = np.zeros(16000, dtype=np.float32)

        result = engine.retranscribe_audio(
            audio,
            "radar",
            "radar target size sml",
        )

        self.assertEqual(result["transcript"], "target size small")
        self.assertEqual(result["domain"], "radar")
        self.assertEqual(
            calls[0][1],
            {
                "language": "en",
                "beam_size": 1,
                "vad_filter": True,
                "condition_on_previous_text": False,
                "initial_prompt": "DCS F-14: TID",
                "hotwords": "radar ; target size small",
                "temperature": 0.0,
                "no_speech_threshold": 0.6,
                "compression_ratio_threshold": 2.4,
                "log_prob_threshold": -1.0,
                "hallucination_silence_threshold": 0.3,
            },
        )

    def test_silence_is_skipped_before_backend_initialization(self):
        engine = self._make_engine()
        engine._ensure_backend = lambda _backend: self.fail(
            "Silent audio should not initialize a recognition backend."
        )

        engine._transcribe_audio(np.zeros(16000, dtype=np.float32), 0.0)

        message, audio, metadata = engine.transcript_event_queue.get_nowait()
        self.assertIn("No speech detected", message)
        self.assertEqual(len(audio), 16000)
        self.assertEqual(metadata["audio_rms"], 0.0)
        self.assertEqual(metadata["transcription_status"], "skipped")
        self.assertEqual(metadata["result_category"], "audio_silent")

if __name__ == "__main__":
    unittest.main()
