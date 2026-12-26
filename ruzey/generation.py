"""Autoregressive generation with temperature, top-k, and repetition control."""
from __future__ import annotations

import torch

from .model import RuzeyLanguageModel
from .tokenizer import ByteTokenizer


@torch.no_grad()
def generate(model: RuzeyLanguageModel, tokenizer: ByteTokenizer,
             prompt: str, max_new_tokens: int = 120,
             temperature: float = 0.8, top_k: int = 40,
             device: str | torch.device = "cpu",
             repetition_penalty: float = 1.0) -> str:
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1")
    if top_k < 0:
        raise ValueError("top_k cannot be negative")
    if repetition_penalty < 1.0:
        raise ValueError("repetition_penalty must be at least 1.0")

    model.eval()
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        prompt_ids = [tokenizer.bos_id]
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        x_cond = x[:, -model.config.max_seq_len:]
        logits, _ = model(x_cond)
        next_logits = logits[:, -1, :] / temperature

        if repetition_penalty > 1.0:
            recent = torch.unique(x[:, -64:])
            next_logits[:, recent] = torch.where(
                next_logits[:, recent] < 0,
                next_logits[:, recent] * repetition_penalty,
                next_logits[:, recent] / repetition_penalty,
            )

        # PAD and BOS are control tokens, not ordinary generated text.
        next_logits[:, tokenizer.pad_id] = float("-inf")
        next_logits[:, tokenizer.bos_id] = float("-inf")

        if top_k > 0:
            k = min(top_k, next_logits.size(-1))
            threshold = torch.topk(next_logits, k).values[:, [-1]]
            next_logits[next_logits < threshold] = float("-inf")

        probabilities = torch.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probabilities, num_samples=1)
        if int(next_id.item()) == tokenizer.eos_id:
            break
        x = torch.cat((x, next_id), dim=1)

    return tokenizer.decode(x[0].tolist())
