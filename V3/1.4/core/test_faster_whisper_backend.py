import sys
import unittest
from pathlib import Path
from queue import Queue
from threading import RLock
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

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
        engine._torch_thread_count = None
        engine.parakeet_backend = None
        engine.prompt_tokenizer = object()
        engine.initial_prompt = "DCS F-14: TID"
        engine.sample_rate = 16000
        engine.transcript_event_queue = Queue()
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
                "condition_on_previous_text": False,
                "initial_prompt": "DCS F-14: TID",
            },
        )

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
                "condition_on_previous_text": False,
                "initial_prompt": "DCS F-14: TID",
                "hotwords": "radar ; target size small",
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
