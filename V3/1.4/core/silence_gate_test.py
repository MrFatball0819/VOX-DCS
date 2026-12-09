import unittest
from queue import Queue
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from jester_voice import JesterVoiceEngine


class SilenceGateTests(unittest.TestCase):
    def make_engine(self):
        engine = JesterVoiceEngine.__new__(JesterVoiceEngine)
        engine.recognition_settings_lock = RLock()
        engine.recognition_inference_lock = RLock()
        engine.recognition_backend = "faster_whisper_small_en"
        engine.use_whisper_prompt = False
        engine.cpu_inference_threads = 4
        engine.model_name = "small.en"
        engine.sample_rate = 16000
        engine.faster_whisper_device = "cpu"
        engine._ensure_backend = Mock()
        engine.faster_whisper_model = SimpleNamespace(
            transcribe=Mock(return_value=(
                iter([SimpleNamespace(text="test")]),
                None,
            ))
        )
        engine.transcript_event_queue = Queue()
        return engine

    def test_recordings_below_threshold_are_skipped(self):
        for dbfs in (-96.7, -48, -45.1):
            with self.subTest(dbfs=dbfs):
                engine = self.make_engine()
                audio = np.full(16000, 10 ** (dbfs / 20), dtype=np.float32)

                engine._transcribe_audio(audio, 0.0)

                engine._ensure_backend.assert_not_called()
                message, _, _, metadata = engine.transcript_event_queue.get_nowait()
                self.assertIn("No speech detected", message)
                self.assertEqual(metadata["result_category"], "audio_silent")
                self.assertEqual(metadata["transcription_status"], "skipped")
                self.assertEqual(metadata["transcript"], "")

    def test_recordings_above_threshold_reach_recognizer(self):
        for dbfs in (-44.9, -41.7):
            with self.subTest(dbfs=dbfs):
                engine = self.make_engine()
                audio = np.full(16000, 10 ** (dbfs / 20), dtype=np.float32)

                engine._transcribe_audio(audio, 0.0)

                engine._ensure_backend.assert_called_once_with(
                    "faster_whisper_small_en"
                )
                engine.faster_whisper_model.transcribe.assert_called_once()
                engine.transcript_event_queue.get_nowait()
                message, _, _, metadata = engine.transcript_event_queue.get_nowait()
                self.assertIn('You said: "test"', message)
                self.assertEqual(metadata["result_category"], "transcribed")


if __name__ == "__main__":
    unittest.main()
