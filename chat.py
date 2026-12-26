from __future__ import annotations

import torch
from ruzey.tokenizer import ByteTokenizer
from ruzey.training import load_checkpoint
from ruzey.generation import generate


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = "checkpoints/ruzey_latest.pt"
    model, checkpoint = load_checkpoint(path, device)
    tokenizer = ByteTokenizer()
    print(f"RUZEY AI 0.1.0 | checkpoint step={checkpoint['step']} | type 'exit' to quit")
    while True:
        prompt = input("\nYOU: ").strip()
        if prompt.lower() in {"exit", "quit"}:
            print("RUZEY: 대화를 종료합니다.")
            break
        print("RUZEY:", generate(model, tokenizer, prompt, device=device))


if __name__ == "__main__":
    main()
