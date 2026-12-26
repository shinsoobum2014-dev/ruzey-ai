"""Training loop and checkpoint utilities."""
from __future__ import annotations

from pathlib import Path
import torch
from .model import RuzeyLanguageModel
from .data import TextBatcher


def save_checkpoint(model: RuzeyLanguageModel, optimizer: torch.optim.Optimizer,
                    step: int, path: str = "checkpoints/ruzey_latest.pt") -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "config": vars(model.config),
    }, target)


def load_checkpoint(path: str, device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    from .model import RuzeyConfig
    config = RuzeyConfig(**checkpoint["config"])
    model = RuzeyLanguageModel(config).to(device)
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint


def train(model: RuzeyLanguageModel, batcher: TextBatcher,
          steps: int = 1000, batch_size: int = 16,
          learning_rate: float = 3e-4, save_path: str = "checkpoints/ruzey_latest.pt",
          log_interval: int = 50) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    model.train()
    for step in range(1, steps + 1):
        x, y = batcher.get_batch(batch_size)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % log_interval == 0:
            print(f"step {step}/{steps} | loss {loss.item():.4f}")
    save_checkpoint(model, optimizer, steps, save_path)
    print(f"Checkpoint saved: {save_path}")
