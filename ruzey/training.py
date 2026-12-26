"""Training, validation, and safe checkpoint utilities."""
from __future__ import annotations

from pathlib import Path
import math
import torch

from .model import RuzeyLanguageModel
from .data import TokenBatcher


def save_checkpoint(model: RuzeyLanguageModel, optimizer: torch.optim.Optimizer,
                    step: int, path: str = "checkpoints/ruzey_latest.pt",
                    best_val_loss: float | None = None) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": int(step),
        "config": vars(model.config),
        "best_val_loss": best_val_loss,
        "format_version": 2,
    }, target)


def load_checkpoint(path: str, device: torch.device):
    from .model import RuzeyConfig

    # weights_only avoids unpickling arbitrary Python objects from a checkpoint.
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = RuzeyConfig(**checkpoint["config"])
    model = RuzeyLanguageModel(config).to(device)
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint


@torch.no_grad()
def estimate_loss(model: RuzeyLanguageModel, batcher: TokenBatcher,
                  batch_size: int = 16, eval_batches: int = 10) -> float:
    was_training = model.training
    model.eval()
    losses = []
    for _ in range(eval_batches):
        x, y = batcher.get_batch(batch_size)
        _, loss = model(x, y)
        losses.append(float(loss.item()))
    if was_training:
        model.train()
    return sum(losses) / max(len(losses), 1)


def train(model: RuzeyLanguageModel, batcher: TokenBatcher,
          steps: int = 1000, batch_size: int = 16,
          learning_rate: float = 3e-4,
          save_path: str = "checkpoints/ruzey_latest.pt",
          log_interval: int = 50,
          eval_batcher: TokenBatcher | None = None,
          eval_interval: int = 100,
          eval_batches: int = 10,
          optimizer_state: dict | None = None,
          start_step: int = 0,
          weight_decay: float = 0.01) -> None:
    if steps < 1:
        raise ValueError("steps must be at least 1.")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    if optimizer_state:
        optimizer.load_state_dict(optimizer_state)

    best_val_loss = None
    model.train()
    final_step = start_step + steps
    for step in range(start_step + 1, final_step + 1):
        x, y = batcher.get_batch(batch_size)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == start_step + 1 or step % log_interval == 0:
            print(f"step {step}/{final_step} | train_loss {loss.item():.4f}")

        if eval_batcher is not None and (step % eval_interval == 0 or step == final_step):
            val_loss = estimate_loss(model, eval_batcher, batch_size, eval_batches)
            print(f"step {step} | validation_loss {val_loss:.4f}")
            if best_val_loss is None or val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, optimizer, step, "checkpoints/ruzey_best.pt", best_val_loss)
            model.train()

    save_checkpoint(model, optimizer, final_step, save_path, best_val_loss)
    print(f"Checkpoint saved: {save_path}")
