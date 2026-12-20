import tempfile
import unittest
from pathlib import Path

import numpy as np

from failed_command_recorder import TrainingRecordingRecorder


class TrainingRecordingRecorderTests(unittest.TestCase):
    def test_records_success_and_failure_with_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            recorder = TrainingRecordingRecorder(Path(temp_dir))
            metadata_path, wav_path = recorder.record(
                outcome="success",
                transcript="Jester radar",
                parser_text="jester radar",
                audio_samples=np.zeros(1600, dtype=np.float32),
                sample_rate=16000,
                recognition_metadata={"backend_id": "sherpa_onnx_sense_voice"},
                telemetry="Aircraft: F-14",
            )

            self.assertTrue(metadata_path.is_file())
            self.assertTrue(wav_path.is_file())
            self.assertIn("success", metadata_path.parts)

            failure_metadata, failure_wav = recorder.record(
                outcome="failure",
                transcript="cheers",
                parser_text="cheers",
                audio_samples=np.ones(1600, dtype=np.float32),
                sample_rate=16000,
            )
            self.assertIn("failure", failure_metadata.parts)
            self.assertTrue(failure_wav.is_file())

    def test_rejects_unknown_outcome(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            recorder = TrainingRecordingRecorder(Path(temp_dir))
            with self.assertRaisesRegex(ValueError, "success or failure"):
                recorder.record(
                    outcome="other",
                    transcript="",
                    parser_text="",
                    audio_samples=np.zeros(1600, dtype=np.float32),
                    sample_rate=16000,
                )


if __name__ == "__main__":
    unittest.main()
