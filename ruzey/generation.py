"""Autoregressive text generation helpers."""
from __future__ import annotations

import torch
from .model import RuzeyLanguageModel
from .tokenizer import ByteTokenizer


@torch.no_grad()
def generate(model: RuzeyLanguageModel, tokenizer: ByteTokenizer,
             prompt: str, max_new_tokens: int = 120,
             temperature: float = 0.8, top_k: int = 40,
             device: str | torch.device = "cpu") -> str:
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")
    model.eval()
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [tokenizer.bos_id]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        x_cond = x[:, -model.config.max_seq_len:]
        logits, _ = model(x_cond)
        logits = logits[:, -1, :] / temperature
        if top_k > 0:
            k = min(top_k, logits.size(-1))
            values, _ = torch.topk(logits, k)
            logits[logits < values[:, [-1]]] = float("-inf")
        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        x = torch.cat((x, next_id), dim=1)
    return tokenizer.decode(x[0].tolist())
