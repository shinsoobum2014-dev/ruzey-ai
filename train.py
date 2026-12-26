from __future__ import annotations

import argparse
import json
import random
import torch
from ruzey.data import TextBatcher, load_text
from ruzey.model import RuzeyConfig, RuzeyLanguageModel
from ruzey.tokenizer import ByteTokenizer
from ruzey.training import train


def main():
    parser = argparse.ArgumentParser(description="Train RUZEY AI from random initialization.")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--data", default="data/raw")
    parser.add_argument("--checkpoint", default="checkpoints/ruzey_latest.pt")
    args = parser.parse_args()

    config_data = json.load(open("config/config.json", encoding="utf-8"))
    mc = config_data["model"]
    tc = config_data["training"]
    seed = tc["seed"]
    random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"RUZEY AI 0.1.0 | device={device}")
    text = load_text(args.data)
    tokenizer = ByteTokenizer()
    batcher = TextBatcher(text, tokenizer, mc["max_seq_len"], device)
    config = RuzeyConfig(**mc)
    model = RuzeyLanguageModel(config).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    train(model, batcher, steps=args.steps or tc["train_steps"],
          batch_size=tc["batch_size"], learning_rate=tc["learning_rate"],
          save_path=args.checkpoint)


if __name__ == "__main__":
    main()
