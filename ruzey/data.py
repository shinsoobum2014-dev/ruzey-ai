"""Text loading and next-token batch sampling."""
from __future__ import annotations

from pathlib import Path
import torch
from .tokenizer import ByteTokenizer


def load_text(directory: str = "data/raw") -> str:
    paths = sorted(Path(directory).glob("*.txt"))
    if not paths:
        raise FileNotFoundError(
            f"No .txt training files found in {directory!r}. Add UTF-8 text files first."
        )
    return "\n\n".join(path.read_text(encoding="utf-8") for path in paths)


class TextBatcher:
    def __init__(self, text: str, tokenizer: ByteTokenizer,
                 block_size: int, device: torch.device):
        ids = tokenizer.encode(text)
        if len(ids) <= block_size:
            raise ValueError(f"Training text needs more than {block_size} bytes; found {len(ids)}.")
        self.data = torch.tensor(ids, dtype=torch.long, device=device)
        self.block_size = block_size
        self.device = device

    def get_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        starts = torch.randint(
            0, len(self.data) - self.block_size - 1, (batch_size,),
            device=self.device
        )
        x = torch.stack([self.data[i:i + self.block_size] for i in starts.tolist()])
        y = torch.stack([self.data[i + 1:i + self.block_size + 1] for i in starts.tolist()])
        return x, y
