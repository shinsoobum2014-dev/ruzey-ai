from __future__ import annotations

import argparse
import json
import random
import torch

from ruzey.data import TokenBatcher, load_text, split_token_ids
from ruzey.model import RuzeyConfig, RuzeyLanguageModel
from ruzey.tokenizer import ByteTokenizer
from ruzey.training import load_checkpoint, train


def main():
    parser = argparse.ArgumentParser(
        description="Train the RUZEY language model from random initialization."
    )
    parser.add_argument("--steps", type=int, default=None, help="Additional training steps.")
    parser.add_argument("--data", default="data/raw", help="Folder containing UTF-8 .txt files.")
    parser.add_argument("--checkpoint", default="checkpoints/ruzey_latest.pt")
    parser.add_argument("--resume", action="store_true", help="Continue from the selected checkpoint.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--eval-interval", type=int, default=None)
    args = parser.parse_args()

    with open("config/config.json", encoding="utf-8") as config_file:
        config_data = json.load(config_file)
    model_config = config_data["model"]
    training_config = config_data["training"]

    seed = int(training_config.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this PyTorch installation.")
    device = torch.device(
        "cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

    print(f"RUZEY AI 0.2.0 | device={device}")
    text = load_text(args.data)
    tokenizer = ByteTokenizer()
    train_ids, val_ids = split_token_ids(
        text, tokenizer, float(training_config.get("val_fraction", 0.05))
    )
    block_size = int(model_config["max_seq_len"])
    train_batcher = TokenBatcher(train_ids, block_size, device)
    val_batcher = TokenBatcher(val_ids, block_size, device)

    start_step = 0
    optimizer_state = None
    if args.resume:
        model, checkpoint = load_checkpoint(args.checkpoint, device)
        optimizer_state = checkpoint.get("optimizer")
        start_step = int(checkpoint.get("step", 0))
        print(f"Resuming from step {start_step}")
    else:
        model = RuzeyLanguageModel(RuzeyConfig(**model_config)).to(device)

    steps = args.steps if args.steps is not None else int(training_config["train_steps"])
    eval_interval = args.eval_interval or int(training_config.get("eval_interval", 100))
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Corpus bytes: {len(train_ids) + len(val_ids):,} | train: {len(train_ids):,} | validation: {len(val_ids):,}")
    print("Note: a small corpus is only suitable for checking the training pipeline.")

    train(
        model, train_batcher,
        steps=steps,
        batch_size=int(training_config["batch_size"]),
        learning_rate=float(training_config["learning_rate"]),
        save_path=args.checkpoint,
        log_interval=int(training_config.get("log_interval", 50)),
        eval_batcher=val_batcher,
        eval_interval=eval_interval,
        eval_batches=int(training_config.get("eval_batches", 10)),
        optimizer_state=optimizer_state,
        start_step=start_step,
        weight_decay=float(training_config.get("weight_decay", 0.01)),
    )


if __name__ == "__main__":
    main()
