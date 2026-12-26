"""UTF-8 corpus loading, deterministic splitting, and efficient next-token batches."""
from __future__ import annotations

from pathlib import Path
import torch

from .tokenizer import ByteTokenizer


def load_text(directory: str = "data/raw") -> str:
    root = Path(directory)
    paths = sorted(root.rglob("*.txt"))
    if not paths:
        raise FileNotFoundError(
            f"No .txt training files found in {str(root)!r}. Add UTF-8 text files first."
        )
    chunks = []
    for path in paths:
        try:
            content = path.read_text(encoding="utf-8").strip()
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path} is not valid UTF-8 text.") from exc
        if content:
            chunks.append(content)
    if not chunks:
        raise ValueError(f"No non-empty UTF-8 text found in {str(root)!r}.")
    return "\n\n".join(chunks)


def split_token_ids(text: str, tokenizer: ByteTokenizer,
                    val_fraction: float = 0.05) -> tuple[list[int], list[int]]:
    if not 0.0 <= val_fraction < 0.5:
        raise ValueError("val_fraction must be in the range [0.0, 0.5).")
    ids = tokenizer.encode(text)
    if len(ids) < 4:
        raise ValueError("Training corpus is too short. Add more text.")
    if val_fraction == 0:
        return ids, ids
    split_at = int(len(ids) * (1.0 - val_fraction))
    split_at = min(max(split_at, 2), len(ids) - 2)
    return ids[:split_at], ids[split_at:]


class TokenBatcher:
    def __init__(self, token_ids: list[int], block_size: int,
                 device: torch.device | str = "cpu"):
        if len(token_ids) <= block_size + 1:
            raise ValueError(
                f"Need at least {block_size + 2} tokens for block_size={block_size}; "
                f"received {len(token_ids)}."
            )
        self.data = torch.tensor(token_ids, dtype=torch.long, device=device)
        self.block_size = block_size
        self.device = torch.device(device)
        self.offsets = torch.arange(block_size, device=self.device)

    def get_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        starts = torch.randint(
            0, len(self.data) - self.block_size - 1, (batch_size,),
            device=self.device
        )
        positions = starts[:, None] + self.offsets[None, :]
        x = self.data[positions]
        y = self.data[positions + 1]
        return x, y


class TextBatcher(TokenBatcher):
    """Compatibility wrapper for callers that still provide raw text."""
    def __init__(self, text: str, tokenizer: ByteTokenizer,
                 block_size: int, device: torch.device | str = "cpu"):
        super().__init__(tokenizer.encode(text), block_size, device)
