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
    history: list[str] = []
    print(f"RUZEY AI 0.2.0 | checkpoint step={checkpoint['step']}")
    print("Commands: /exit, /clear, /help")
    print("Reminder: this is an experimental model; output may be random or incorrect.")

    while True:
        try:
            user_text = input("\nYOU: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nRUZEY: 대화를 종료합니다.")
            break

        if user_text.lower() in {"/exit", "exit", "quit"}:
            print("RUZEY: 대화를 종료합니다.")
            break
        if user_text == "/clear":
            history.clear()
            print("RUZEY: 대화 문맥을 초기화했어.")
            continue
        if user_text == "/help":
            print(" /clear : 대화 문맥 초기화\n /exit  : 종료")
            continue
        if not user_text:
            continue

        history.append(f"사용자: {user_text}\nRUZEY:")
        prompt = "\n".join(history[-6:])
        answer = generate(
            model, tokenizer, prompt,
            max_new_tokens=120, temperature=0.8, top_k=40,
            device=device, repetition_penalty=1.08
        )
        # Keep the generated continuation as context for the next turn.
        continuation = answer[len(prompt):].strip() if answer.startswith(prompt) else answer
        print("RUZEY:", continuation)
        history[-1] = f"사용자: {user_text}\nRUZEY: {continuation}"


if __name__ == "__main__":
    main()
