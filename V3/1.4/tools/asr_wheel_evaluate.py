import argparse
import json
import random
import re
from pathlib import Path


def normalized_words(text):
    return re.findall(r"[A-Z0-9]+", text.upper())


def word_errors(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for index, word in enumerate(reference, 1):
        current = [index]
        for column, actual in enumerate(hypothesis, 1):
            current.append(min(
                previous[column] + 1,
                current[column - 1] + 1,
                previous[column - 1] + (word != actual),
            ))
        previous = current
    return previous[-1]


def evaluate(args):
    import sherpa_onnx
    import soundfile

    if not (args.corpus / "metadata.json").is_file():
        raise ValueError("The corpus is incomplete: metadata.json is missing.")
    records = [
        json.loads(line)
        for line in (args.corpus / "manifest.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    records = [record for record in records if record["split"] == "test"]
    random.Random(args.seed).shuffle(records)
    if args.max_recordings:
        records = records[:args.max_recordings]
    if not records:
        raise ValueError("No test recordings selected.")
    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(args.tokens),
        encoder=str(args.encoder),
        decoder=str(args.decoder),
        joiner=str(args.joiner),
        num_threads=4,
        sample_rate=16000,
        feature_dim=80,
        decoding_method="modified_beam_search",
        max_active_paths=4,
        hotwords_score=3.0,
        hotwords_file=str(args.hotwords),
        model_type="zipformer2",
        modeling_unit="bpe",
        bpe_vocab=str(args.bpe_vocab),
        provider="cpu",
        debug=False,
    )
    results = []
    for start in range(0, len(records), args.batch_size):
        batch = records[start:start + args.batch_size]
        streams = []
        for record in batch:
            audio, sample_rate = soundfile.read(
                args.corpus / record["wav"], dtype="float32"
            )
            if sample_rate != 16000 or audio.ndim != 1:
                raise ValueError(f"Invalid evaluation audio: {record['wav']}")
            stream = recognizer.create_stream()
            stream.accept_waveform(sample_rate, audio.tolist())
            stream.input_finished()
            streams.append(stream)
        while True:
            ready = [stream for stream in streams if recognizer.is_ready(stream)]
            if not ready:
                break
            recognizer.decode_streams(ready)
        for record, stream in zip(batch, streams):
            hypothesis = recognizer.get_result(stream).strip()
            expected_words = normalized_words(record["reference"])
            actual_words = normalized_words(hypothesis)
            results.append({
                **record,
                "hypothesis": hypothesis,
                "exact": expected_words == actual_words,
                "word_errors": word_errors(expected_words, actual_words),
                "reference_words": len(expected_words),
            })
        if len(results) % 200 == 0:
            print(f"Decoded {len(results)} recordings", flush=True)

    word_count = sum(result["reference_words"] for result in results)
    if not word_count:
        raise ValueError("No reference words in the evaluation set.")
    output = {
        "model": args.name,
        "count": len(results),
        "exact": sum(result["exact"] for result in results),
        "word_errors": sum(result["word_errors"] for result in results),
        "reference_words": word_count,
        "results": results,
    }
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(output, destination, indent=2)
        destination.write("\n")
    print(
        f"{args.name}: {output['exact']}/{output['count']} exact; "
        f"WER {output['word_errors'] / word_count:.2%}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate held-out wheel voices.")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--name", required=True)
    for name in ("encoder", "decoder", "joiner", "tokens", "bpe-vocab", "hotwords", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-recordings", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_recordings < 0:
        parser.error("batch size must be positive and max recordings non-negative")
    evaluate(args)


if __name__ == "__main__":
    main()
