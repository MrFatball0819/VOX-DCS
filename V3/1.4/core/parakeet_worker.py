import contextlib
import json
import os
import sys
import traceback


PROTOCOL_OUTPUT = sys.stdout


def send_response(response):
    PROTOCOL_OUTPUT.write(json.dumps(response, ensure_ascii=True) + "\n")
    PROTOCOL_OUTPUT.flush()


def main():
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import torch

            device = "cpu"
            cpu_threads = int(
                os.environ.get("VOX_DCS_CPU_INFERENCE_THREADS", "4")
            )
            if cpu_threads not in {2, 4, 6, 8}:
                raise ValueError(
                    "CPU inference threads must be one of 2, 4, 6, or 8."
                )
            torch.set_num_threads(cpu_threads)
            import nemo.collections.asr as nemo_asr

            model = nemo_asr.models.ASRModel.from_pretrained(
                model_name="nvidia/parakeet-tdt-0.6b-v2"
            )
            model = model.to(torch.device(device))
        send_response({"type": "ready", "device": device})
    except Exception as error:
        error_message = str(error)
        if "sentencepiece" in error_message.lower():
            error_message = (
                "Missing optional dependency 'sentencepiece'. Install it in "
                "the Parakeet worker environment with "
                "'python -m pip install sentencepiece'."
            )
        elif "nemo" in error_message.lower():
            error_message = (
                "NeMo ASR could not be loaded. Verify the separate Parakeet "
                "Python environment and NeMo 3.0.0 installation."
            )
        send_response(
            {
                "type": "startup_error",
                "error": f"{error_message}\n{traceback.format_exc()}",
            }
        )
        return 1

    for line in sys.stdin:
        request = {}
        request_id = None
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("Transcription request must be a JSON object.")
            request_id = request.get("request_id")
            audio_path = request.get("audio_path")
            if not isinstance(request_id, str) or not isinstance(audio_path, str):
                raise ValueError("Invalid transcription request.")
            with contextlib.redirect_stdout(sys.stderr):
                hypotheses = model.transcribe(
                    [audio_path],
                    batch_size=1,
                    verbose=False,
                )
            hypothesis = hypotheses[0]
            transcript = (
                hypothesis.text
                if hasattr(hypothesis, "text")
                else str(hypothesis)
            )
            send_response(
                {
                    "request_id": request_id,
                    "ok": True,
                    "transcript": transcript,
                }
            )
        except Exception as error:
            send_response(
                {
                    "request_id": request_id,
                    "ok": False,
                    "error": f"{error}\n{traceback.format_exc()}",
                }
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
