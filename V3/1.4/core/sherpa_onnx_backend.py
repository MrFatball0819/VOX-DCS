import json
import os
import re
import tarfile
import threading
import urllib.request
from pathlib import Path


BACKEND_NAME = "Sherpa-ONNX Streaming Zipformer EN"
MODEL_DIRECTORY_NAME = "sherpa-onnx-streaming-zipformer-en-2023-06-26"
EXPERIMENTAL_MODEL_DIRECTORY_NAME = "sherpa-onnx-jester-wheel-experimental"
SYNTHETIC_MODEL_DIRECTORY_NAME = "sherpa-onnx-jester-synthetic-experimental"
MODEL_ARCHIVE_NAME = "streaming-zipformer-en-int8.tar.bz2"
MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2"
)


class SherpaOnnxBackend:
    def __init__(
        self, on_log=None, cpu_inference_threads=4, experimental=False,
        synthetic=False,
    ):
        self.on_log = on_log
        self.cpu_inference_threads = cpu_inference_threads
        self.experimental = experimental or synthetic
        self.synthetic = synthetic
        self.recognizer = None
        self.device = "cpu"
        self.request_lock = threading.Lock()
        self.hotwords_file = None
        self.hotwords_signature = None
        self.cache_dir = (
            Path(os.environ.get("LOCALAPPDATA", Path.home()))
            / "VOX-DCS"
            / "asr-sherpa"
        )

    def _log(self, message):
        if self.on_log:
            self.on_log(message)

    def _find_model_files(self):
        if self.experimental:
            directory = (
                SYNTHETIC_MODEL_DIRECTORY_NAME
                if self.synthetic else EXPERIMENTAL_MODEL_DIRECTORY_NAME
            )
            model_dir = self.cache_dir / directory
            candidates = {
                name: [model_dir / f"{name}.onnx"]
                for name in ("encoder", "decoder", "joiner")
            }
        else:
            model_dir = self.cache_dir / MODEL_DIRECTORY_NAME
            candidates = {
                name: [
                    model_dir / f"{name}-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
                    model_dir / f"{name}-epoch-99-avg-1-chunk-16-left-128.onnx",
                ]
                for name in ("encoder", "decoder", "joiner")
            }
        candidates["tokens"] = [model_dir / "tokens.txt"]
        candidates["bpe_model"] = [model_dir / "bpe.model"]

        resolved = {}
        for name, paths in candidates.items():
            resolved[name] = next((path for path in paths if path.is_file()), None)
            if resolved[name] is None:
                return None
        return resolved

    def _download_model(self):
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        archive_path = self.cache_dir / MODEL_ARCHIVE_NAME
        if archive_path.is_file():
            archive_path.unlink()

        self._log(
            "[VOICE] Downloading Sherpa-ONNX streaming English transducer..."
        )
        urllib.request.urlretrieve(MODEL_URL, archive_path)
        self._log(
            "[VOICE] Extracting Sherpa-ONNX streaming English transducer..."
        )
        with tarfile.open(archive_path, "r:bz2") as archive:
            archive.extractall(self.cache_dir)
        archive_path.unlink(missing_ok=True)

    def set_cpu_inference_threads(self, cpu_inference_threads):
        if cpu_inference_threads != self.cpu_inference_threads:
            self.cpu_inference_threads = cpu_inference_threads
            self.recognizer = None
            self.hotwords_signature = None

    def _export_bpe_vocab(self, bpe_model):
        import sentencepiece as spm

        bpe_vocab = bpe_model.with_name("bpe.vocab")
        if bpe_vocab.is_file():
            return bpe_vocab

        processor = spm.SentencePieceProcessor()
        processor.load(str(bpe_model))
        with bpe_vocab.open("w", encoding="utf-8") as output:
            for piece_id in range(processor.get_piece_size()):
                piece = processor.id_to_piece(piece_id)
                score = processor.get_score(piece_id)
                output.write(f"{piece} {score:.9f}\n")
        return bpe_vocab

    def _write_hotwords(self, context_terms):
        from resource_paths import get_application_resource_root

        vocabulary_path = (
            get_application_resource_root() / "core" / "vocabulary.json"
        )
        with vocabulary_path.open("r", encoding="utf-8") as vocabulary_file:
            vocabulary = json.load(vocabulary_file)
        static_terms = [
            part.strip()
            for section in ("domain_terms", "confusable_phrases")
            for entry in vocabulary.get(section, [])
            for part in re.split(r"[;/]", entry)
            if part.strip()
        ]
        terms = [
            re.sub(
                r"^Current Jester menu:\s*",
                "",
                str(term).strip(),
                flags=re.IGNORECASE,
            )
            for term in (context_terms or [])
            if str(term).strip()
        ]
        terms = list(dict.fromkeys(
            ["Jester", "Jester please", "Jester master arm", "Jester radar"]
            + static_terms
            + terms
        ))
        signature = tuple(terms)
        if signature == self.hotwords_signature and self.hotwords_file is not None:
            return

        hotwords_name = (
            "jester-hotwords-synthetic-experimental.txt"
            if self.synthetic
            else "jester-hotwords-experimental.txt"
            if self.experimental
            else "jester-hotwords.txt"
        )
        self.hotwords_file = self.cache_dir / hotwords_name
        with self.hotwords_file.open("w", encoding="utf-8") as hotwords:
            for term in terms:
                hotwords.write(f"{term.upper()} :3.0\n")
        self.hotwords_signature = signature
        self.recognizer = None

    def start(self, context_terms=None):
        if self.recognizer is not None:
            self._write_hotwords(context_terms)
            if self.recognizer is not None:
                return

        try:
            import sherpa_onnx
        except ImportError as error:
            raise RuntimeError(
                "Sherpa-ONNX is not installed. Install "
                "requirements-sherpa-onnx.txt."
            ) from error

        model_files = self._find_model_files()
        if model_files is None:
            if self.experimental:
                directory = (
                    SYNTHETIC_MODEL_DIRECTORY_NAME
                    if self.synthetic else EXPERIMENTAL_MODEL_DIRECTORY_NAME
                )
                raise FileNotFoundError(
                    "Experimental Jester model is incomplete or missing in "
                    f"{self.cache_dir / directory}; "
                    "see BETA-README.md for the required model files."
                )
            self._download_model()
            model_files = self._find_model_files()
        if model_files is None:
            raise RuntimeError(
                "Sherpa-ONNX streaming transducer model download is incomplete."
            )

        bpe_vocab = self._export_bpe_vocab(model_files["bpe_model"])
        self._write_hotwords(context_terms)

        model_name = (
            "experimental synthetic Jester Zipformer"
            if self.synthetic
            else "experimental Jester wheel Zipformer"
            if self.experimental
            else "streaming English Zipformer"
        )
        self._log(f"[VOICE] Loading Sherpa-ONNX {model_name}...")
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(model_files["tokens"]),
            encoder=str(model_files["encoder"]),
            decoder=str(model_files["decoder"]),
            joiner=str(model_files["joiner"]),
            num_threads=self.cpu_inference_threads,
            sample_rate=16000,
            feature_dim=80,
            decoding_method="modified_beam_search",
            max_active_paths=4,
            hotwords_score=3.0,
            hotwords_file=str(self.hotwords_file),
            model_type="zipformer2",
            modeling_unit="bpe",
            bpe_vocab=str(bpe_vocab),
            provider="cpu",
            debug=False,
        )
        self._log(f"[VOICE] Sherpa-ONNX {model_name} ready on CPU.")

    def transcribe(self, audio, sample_rate, context_terms=None):
        if sample_rate != 16000:
            raise ValueError("Sherpa-ONNX streaming model expects 16000 Hz audio.")

        self.start(context_terms)
        with self.request_lock:
            import numpy as np

            stream = self.recognizer.create_stream()
            stream.accept_waveform(
                sample_rate,
                np.asarray(audio, dtype=np.float32).tolist(),
            )
            stream.input_finished()
            while self.recognizer.is_ready(stream):
                self.recognizer.decode_stream(stream)
            result = self.recognizer.get_result(stream)
            if isinstance(result, str):
                return result.strip()
            return str(getattr(result, "text", "")).strip()
