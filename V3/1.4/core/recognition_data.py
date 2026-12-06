import json
import threading
from pathlib import Path


class RecognitionDataRecorder:
    def __init__(self, output_path: Path):
        self.output_path = output_path
        self.lock = threading.Lock()

    def append(self, record: dict):
        serialized = json.dumps(
            record,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        with self.lock:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            with self.output_path.open(
                "a",
                encoding="utf-8",
                newline="\n",
            ) as file:
                file.write(serialized + "\n")
