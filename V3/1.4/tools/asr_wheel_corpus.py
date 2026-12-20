import argparse
import hashlib
import json
import re
from pathlib import Path


VOICES = (
    ("train", "US", "ljspeech"),
    ("train", "GB", "alba"),
    ("test", "US", "joe"),
    ("test", "GB", "cori"),
)
SPELLED_TERMS = {
    "atc", "bcn", "bvr", "cms", "iff", "rwr", "rws",
    "stt", "tid", "tld", "tr", "tws", "vid", "wcs", "wpt",
}


def prepare_text(phrase, number_to_words):
    def expand_number(match):
        prefix, digits, suffix = match.groups()
        number = number_to_words(int(digits)).replace("-", " ").replace(",", "")
        return " ".join(part for part in (prefix, number, suffix) if part)

    reference = re.sub(
        r"\b([a-z]*)(\d+)([a-z]*)\b",
        expand_number,
        phrase.lower(),
    )
    reference = " ".join(reference.split()).upper()
    reference = re.sub(r"\bNM\b", "NAUTICAL MILES", reference)
    spoken = " ".join(
        " ".join(token) if token.lower() in SPELLED_TERMS else token
        for token in reference.split()
    )
    return reference, spoken


def generate_corpus(inventory_path, voice_directory, model_path, output):
    import numpy as np
    import onnxruntime
    import sentencepiece
    import soundfile
    import torch
    import torchaudio.functional as audio_functional
    from num2words import num2words
    from piper_tts import PiperConfig, PiperVoice

    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    phrases = inventory["phrases"]
    if not phrases:
        raise ValueError("The wheel inventory contains no phrases.")
    processor = sentencepiece.SentencePieceProcessor(model_file=str(model_path))
    prepared = []
    for item in phrases:
        reference, spoken = prepare_text(item["text"], num2words)
        if processor.unk_id() in processor.encode(reference, out_type=int):
            raise ValueError(f"Unrepresentable training text: {reference!r}")
        prepared.append((item, reference, spoken))

    output.mkdir(parents=True, exist_ok=False)
    manifest_path = output / "manifest.jsonl"
    count = 0
    torch.set_num_threads(4)
    with manifest_path.open("x", encoding="utf-8") as manifest:
        for split, accent, name in VOICES:
            model = voice_directory / f"en_{accent}-{name}-medium.onnx"
            config = json.loads(Path(f"{model}.json").read_text(encoding="utf-8"))
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = 4
            options.inter_op_num_threads = 1
            voice = PiperVoice(
                session=onnxruntime.InferenceSession(
                    str(model), sess_options=options, providers=["CPUExecutionProvider"]
                ),
                config=PiperConfig.from_dict(config),
            )
            for index, (item, reference, spoken) in enumerate(prepared):
                prefixed = (index % 2 == 0) == (accent == "GB")
                if split == "test":
                    prefixed = not prefixed
                if prefixed:
                    reference = f"JESTER {reference}"
                    spoken = f"JESTER {spoken}"
                chunks = list(voice.synthesize(spoken))
                if not chunks or any(chunk.sample_rate != chunks[0].sample_rate for chunk in chunks):
                    raise ValueError(f"Invalid synthesized audio for {spoken!r}")
                audio = np.concatenate(
                    [chunk.audio_float_array for chunk in chunks]
                ).astype(np.float32)
                if audio.size == 0 or not np.isfinite(audio).all():
                    raise ValueError(f"Invalid synthesized audio for {spoken!r}")
                audio = audio_functional.resample(
                    torch.from_numpy(audio), chunks[0].sample_rate, 16000
                ).numpy()
                audio = np.concatenate((audio, np.zeros(24000, dtype=np.float32)))
                relative = Path(split) / accent / name / f"{index:05d}.wav"
                destination = output / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                soundfile.write(destination, audio, 16000, subtype="PCM_16")
                record = {
                    "split": split,
                    "accent": accent,
                    "voice": name,
                    "source_phrase": item["text"],
                    "action_ids": item["action_ids"],
                    "reference": reference,
                    "synthesis_text": spoken,
                    "wav": relative.as_posix(),
                }
                manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
                if count % 200 == 0:
                    manifest.flush()
                    print(f"Generated {count} recordings", flush=True)

    digest = hashlib.sha256(inventory_path.read_bytes()).hexdigest()
    metadata = {
        "inventory_sha256": digest,
        "phrase_count": len(prepared),
        "action_count": len(inventory["action_ids"]),
        "recording_count": count,
        "voices": [list(voice) for voice in VOICES],
        "sample_rate": 16000,
        "tail_silence_seconds": 1.5,
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Generated {count} recordings in {output}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate separate US/GB training and test recordings."
    )
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--voices", type=Path, required=True)
    parser.add_argument("--bpe-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate_corpus(args.inventory, args.voices, args.bpe_model, args.output)


if __name__ == "__main__":
    main()
