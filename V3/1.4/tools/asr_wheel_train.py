import argparse
import json
import random
import sys
from pathlib import Path


def train(args):
    import sentencepiece
    import soundfile
    import torch
    import torchaudio.compliance.kaldi as kaldi
    from torch.nn.utils.rnn import pad_sequence

    recipe = args.icefall / "egs" / "librispeech" / "ASR" / "zipformer"
    sys.path[:0] = [str(recipe), str(args.icefall)]
    import train as icefall_train

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment.")
    if not (args.corpus / "metadata.json").is_file():
        raise ValueError("The corpus is incomplete: metadata.json is missing.")
    records = [
        json.loads(line)
        for line in (args.corpus / "manifest.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    records = [record for record in records if record["split"] == "train"]
    if not records:
        raise ValueError("The corpus has no training recordings.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(args.bpe_model))
    params = icefall_train.get_params()
    params.update(
        vars(icefall_train.get_parser().parse_args([
            "--causal", "true",
            "--chunk-size", "16",
            "--left-context-frames", "128",
        ]))
    )
    params.blank_id = tokenizer.piece_to_id("<blk>")
    params.sos_id = params.eos_id = tokenizer.piece_to_id("<sos/eos>")
    params.vocab_size = tokenizer.get_piece_size()
    params.batch_idx_train = params.warm_step
    params.spec_aug_time_warp_factor = 0
    model = icefall_train.get_model(params)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to("cuda")
    icefall_train.set_batch_count(model, 150000)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "settings.json").write_text(
        json.dumps({key: str(value) for key, value in vars(args).items()}, indent=2)
        + "\n",
        encoding="utf-8",
    )

    for epoch in range(1, args.epochs + 1):
        random.shuffle(records)
        loss_sum = 0.0
        batches = 0
        for start in range(0, len(records), args.batch_size):
            batch_records = records[start:start + args.batch_size]
            features = []
            for record in batch_records:
                audio, sample_rate = soundfile.read(
                    args.corpus / record["wav"], dtype="float32"
                )
                if sample_rate != 16000 or audio.ndim != 1:
                    raise ValueError(f"Invalid training audio: {record['wav']}")
                feature = kaldi.fbank(
                    torch.from_numpy(audio).unsqueeze(0) * 32768,
                    num_mel_bins=80,
                    sample_frequency=16000,
                    high_freq=-400,
                    dither=0,
                    snip_edges=False,
                )
                features.append(feature)
            batch = {
                "inputs": pad_sequence(features, batch_first=True, padding_value=-23.02585),
                "supervisions": {
                    "num_frames": torch.tensor([len(feature) for feature in features]),
                    "text": [record["reference"] for record in batch_records],
                },
            }
            optimizer.zero_grad(set_to_none=True)
            loss, _ = icefall_train.compute_loss(
                params, model, tokenizer, batch, is_training=True
            )
            loss = loss / len(batch_records)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}, batch {batches}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss.item()
            batches += 1
            if batches % 50 == 0:
                print(f"Epoch {epoch}, batch {batches}, mean loss {loss_sum / batches:.3f}", flush=True)
        destination = args.output / f"epoch-{epoch}.pt"
        torch.save({"model": model.cpu().state_dict()}, destination)
        model.to("cuda")
        print(f"Saved {destination}; mean loss {loss_sum / batches:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a separate streaming Zipformer.")
    parser.add_argument("--icefall", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bpe-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.00002)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch size and learning rate must be positive")
    train(args)


if __name__ == "__main__":
    main()
