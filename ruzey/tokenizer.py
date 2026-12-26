"""A simple UTF-8 byte tokenizer with three reserved token IDs.

IDs 0..255 represent raw bytes. 256=PAD, 257=BOS, 258=EOS.
This tokenizer is intentionally simple and lossless; it is not a learned BPE tokenizer.
"""
from __future__ import annotations

PAD_ID = 256
BOS_ID = 257
EOS_ID = 258
VOCAB_SIZE = 259


class ByteTokenizer:
    vocab_size = VOCAB_SIZE
    pad_id = PAD_ID
    bos_id = BOS_ID
    eos_id = EOS_ID

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = list(text.encode("utf-8"))
        if add_special_tokens:
            return [BOS_ID, *ids, EOS_ID]
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        data = bytearray()
        for token_id in ids:
            if 0 <= token_id <= 255:
                data.append(token_id)
            elif not skip_special_tokens:
                data.extend(f"<|{token_id}|>".encode("ascii"))
        return data.decode("utf-8", errors="replace")
