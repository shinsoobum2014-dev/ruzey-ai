from __future__ import annotations

import argparse
import json
import math
import torch

from ruzey.data import TokenBatcher, load_text, split_token_ids
from ruzey.tokenizer import ByteTokenizer
from ruzey.training import estimate_loss, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained RUZEY checkpoint.")
    parser.add_argument("--checkpoint", default="checkpoints/ruzey_latest.pt")
    parser.add_argument("--data", default="data/raw")
    parser.add_argument("--batches", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    with open("config/config.json", encoding="utf-8") as file:
        config = json.load(file)
    text = load_text(args.data)
    _, val_ids = split_token_ids(
        text, ByteTokenizer(), float(config["training"].get("val_fraction", 0.05))
    )
    batcher = TokenBatcher(val_ids, model.config.max_seq_len, device)
    loss = estimate_loss(
        model, batcher,
        batch_size=int(config["training"]["batch_size"]),
        eval_batches=args.batches,
    )
    try:
        perplexity = math.exp(loss)
    except OverflowError:
        perplexity = float("inf")

    print("RUZEY AI evaluation")
    print(f"checkpoint step: {checkpoint.get('step', 'unknown')}")
    print(f"validation loss: {loss:.4f}")
    print(f"byte-level perplexity: {perplexity:.2f}")
    print("Note: byte-level perplexity is not directly comparable to word-tokenized models.")


if __name__ == "__main__":
    main()
