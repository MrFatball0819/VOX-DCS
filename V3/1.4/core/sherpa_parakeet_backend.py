import os
import threading
from pathlib import Path

import numpy as np

from sherpa_onnx_backend import SherpaOnnxBackend


MODEL_REPOSITORY = "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
MODEL_REVISION = "84b478d541cdbf0c296a7ab5f1e20a6f8f998114"


class SherpaParakeetBackend:
    def __init__(self, on_log=None, cpu_inference_threads=4):
        self.on_log = on_log
        self.cpu_inference_threads = cpu_inference_threads
        self.recognizer = None
        self.device = "cpu"
        self.request_lock = threading.Lock()
        self.cache_dir = (
            Path(os.environ.get("LOCALAPPDATA", Path.home()))
            / "VOX-DCS"
            / "asr-sherpa"
            / "parakeet-tdt-v2-int8"
        )

    def _log(self, message):
        if self.on_log:
            self.on_log(message)

    def set_cpu_inference_threads(self, cpu_inference_threads):
        if self.cpu_inference_threads != cpu_inference_threads:
            self.cpu_inference_threads = cpu_inference_threads
            self.recognizer = None

    def _write_bpe_vocab(self, tokens_path):
        lines = tokens_path.read_text(encoding="utf-8").splitlines()
        tokens = [line.rsplit(" ", 1) for line in lines]
        if (
            len(tokens) != 1025
            or any(len(token) != 2 or token[1] != str(i)
                   for i, token in enumerate(tokens))
            or tokens[0][0] != "<unk>"
            or tokens[-1][0] != "<blk>"
        ):
            raise ValueError("Unexpected Parakeet token list; cannot generate BPE vocabulary.")
        vocab = self.cache_dir / "parakeet-bpe.vocab"
        # This pinned model's SentencePiece BPE scores follow token order.
        vocab.write_text(
            "\n".join(
                f"{piece}\t{0 if i == 0 else -(i - 1)}"
                for i, (piece, _) in enumerate(tokens[:-1])
            ) + "\n",
            encoding="utf-8",
        )
        return vocab

    def _write_hotwords(self):
        helper = SherpaOnnxBackend()
        helper.cache_dir = self.cache_dir
        helper._write_hotwords([])
        source = helper.hotwords_file.read_text(encoding="utf-8")
        words = [
            line.rsplit(" :", 1)[0].strip().lower()
            for line in source.splitlines() if line.strip()
        ]
        words = list(dict.fromkeys(words + [word.capitalize() for word in words]))
        hotwords = self.cache_dir / "parakeet-hotwords.txt"
        hotwords.write_text("\n".join(words) + "\n", encoding="utf-8")
        return hotwords

    def start(self):
        if self.recognizer is not None:
            return
        try:
            import sherpa_onnx
            from huggingface_hub import snapshot_download
        except ImportError as error:
            raise RuntimeError(
                "Parakeet requires sherpa-onnx and huggingface_hub. Install "
                "requirements-sherpa-onnx.txt."
            ) from error

        self._log("[VOICE] Loading experimental Parakeet TDT V2 INT8 on CPU; "
                  "the model downloads on first use.")
        model_dir = Path(snapshot_download(
            MODEL_REPOSITORY,
            revision=MODEL_REVISION,
            allow_patterns=[
                "encoder.int8.onnx", "decoder.int8.onnx",
                "joiner.int8.onnx", "tokens.txt",
            ],
        ))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        vocab = self._write_bpe_vocab(model_dir / "tokens.txt")
        hotwords = self._write_hotwords()
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(model_dir / "encoder.int8.onnx"),
            decoder=str(model_dir / "decoder.int8.onnx"),
            joiner=str(model_dir / "joiner.int8.onnx"),
            tokens=str(model_dir / "tokens.txt"),
            num_threads=self.cpu_inference_threads,
            model_type="nemo_transducer",
            provider="cpu",
            max_active_paths=4,
            decoding_method="modified_beam_search",
            modeling_unit="bpe",
            bpe_vocab=str(vocab),
            hotwords_file=str(hotwords),
            hotwords_score=1.5,
        )
        self._log("[VOICE] Experimental Parakeet TDT V2 INT8 ready on CPU.")

    def transcribe(self, audio, sample_rate):
        if sample_rate != 16000:
            raise ValueError("Parakeet expects audio sampled at 16000 Hz.")
        self.start()
        with self.request_lock:
            stream = self.recognizer.create_stream()
            stream.accept_waveform(sample_rate, np.asarray(audio, dtype=np.float32))
            self.recognizer.decode_stream(stream)
            return stream.result.text.strip()
