import json
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


class FailedCommandRecorder:
    MAX_RECORDINGS = 50

    def __init__(self, storage_dir: Path):
        self.storage_dir = storage_dir

    def record(
        self,
        transcript: str,
        parser_text: str,
        audio_samples,
        sample_rate: int,
        telemetry: str = None,
    ):
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc)
        stem = (
            f"failure_{timestamp.strftime('%Y%m%dT%H%M%S_%fZ')}_"
            f"{uuid.uuid4().hex[:8]}"
        )
        wav_path = self.storage_dir / f"{stem}.wav"
        metadata_path = self.storage_dir / f"{stem}.json"

        samples = np.asarray(audio_samples, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            raise ValueError("Cannot save an empty audio recording.")
        pcm_samples = (
            np.clip(samples, -1.0, 1.0) * 32767
        ).astype("<i2")

        with wave.open(str(wav_path), "wb") as audio_file:
            audio_file.setnchannels(1)
            audio_file.setsampwidth(2)
            audio_file.setframerate(sample_rate)
            audio_file.writeframes(pcm_samples.tobytes())

        metadata = {
            "timestamp_utc": timestamp.isoformat(timespec="milliseconds"),
            "transcript": transcript,
            "parser_text": parser_text,
            "outcome": "no_matching_action",
            "telemetry": telemetry,
            "audio_file": wav_path.name,
        }
        try:
            metadata_path.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError as error:
            try:
                wav_path.unlink()
            except FileNotFoundError:
                pass
            except OSError as cleanup_error:
                raise OSError(
                    f"{error}; could not remove incomplete recording "
                    f"{wav_path}: {cleanup_error}"
                ) from error
            raise

        self._prune_old_recordings()
        return metadata_path, wav_path

    def _prune_old_recordings(self):
        metadata_files = sorted(
            self.storage_dir.glob("failure_*.json"),
            key=lambda path: path.name,
            reverse=True,
        )
        retained_audio = {
            metadata_path.with_suffix(".wav").name
            for metadata_path in metadata_files[: self.MAX_RECORDINGS]
        }
        for metadata_path in metadata_files[self.MAX_RECORDINGS :]:
            audio_path = metadata_path.with_suffix(".wav")
            metadata_path.unlink()
            if audio_path.exists():
                audio_path.unlink()

        for audio_path in self.storage_dir.glob("failure_*.wav"):
            if audio_path.name not in retained_audio and not audio_path.with_suffix(
                ".json"
            ).exists():
                audio_path.unlink()


class TrainingRecordingRecorder:
    MAX_RECORDINGS_PER_OUTCOME = 500

    def __init__(self, storage_dir: Path):
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        (self.storage_dir / "success").mkdir(parents=True, exist_ok=True)
        (self.storage_dir / "failure").mkdir(parents=True, exist_ok=True)

    def record(
        self,
        outcome,
        transcript,
        parser_text,
        audio_samples,
        sample_rate,
        recognition_metadata=None,
        telemetry=None,
    ):
        if outcome not in {"success", "failure"}:
            raise ValueError("Training recording outcome must be success or failure.")

        samples = np.asarray(audio_samples, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            raise ValueError("Cannot save an empty training recording.")

        timestamp = datetime.now(timezone.utc)
        stem = (
            f"{outcome}_{timestamp.strftime('%Y%m%dT%H%M%S_%fZ')}_"
            f"{uuid.uuid4().hex[:8]}"
        )
        outcome_dir = self.storage_dir / outcome
        wav_path = outcome_dir / f"{stem}.wav"
        metadata_path = outcome_dir / f"{stem}.json"

        pcm_samples = (
            np.clip(samples, -1.0, 1.0) * 32767
        ).astype("<i2")
        with wave.open(str(wav_path), "wb") as audio_file:
            audio_file.setnchannels(1)
            audio_file.setsampwidth(2)
            audio_file.setframerate(sample_rate)
            audio_file.writeframes(pcm_samples.tobytes())

        metadata = {
            "timestamp_utc": timestamp.isoformat(timespec="milliseconds"),
            "outcome": outcome,
            "transcript": transcript,
            "parser_text": parser_text,
            "recognition_metadata": recognition_metadata or {},
            "telemetry": telemetry,
            "audio_file": wav_path.name,
        }
        try:
            metadata_path.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError:
            wav_path.unlink(missing_ok=True)
            raise

        self._prune_outcome(outcome)
        return metadata_path, wav_path

    def _prune_outcome(self, outcome):
        outcome_dir = self.storage_dir / outcome
        metadata_files = sorted(
            outcome_dir.glob(f"{outcome}_*.json"),
            key=lambda path: path.name,
            reverse=True,
        )
        retained_audio = {
            path.with_suffix(".wav").name
            for path in metadata_files[: self.MAX_RECORDINGS_PER_OUTCOME]
        }
        for metadata_path in metadata_files[self.MAX_RECORDINGS_PER_OUTCOME :]:
            metadata_path.unlink(missing_ok=True)
            metadata_path.with_suffix(".wav").unlink(missing_ok=True)
        for audio_path in outcome_dir.glob(f"{outcome}_*.wav"):
            if audio_path.name not in retained_audio:
                audio_path.unlink(missing_ok=True)
