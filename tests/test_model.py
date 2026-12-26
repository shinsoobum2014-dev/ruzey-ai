import torch

from ruzey.model import RuzeyConfig, RuzeyLanguageModel
from ruzey.tokenizer import ByteTokenizer, VOCAB_SIZE
from ruzey.data import TokenBatcher, split_token_ids
from ruzey.generation import generate


def test_byte_tokenizer_round_trip():
    tokenizer = ByteTokenizer()
    text = "RUZEY AI 안녕하세요!"
    assert tokenizer.decode(tokenizer.encode(text)) == text
    assert tokenizer.vocab_size == VOCAB_SIZE


def test_model_forward_and_loss():
    config = RuzeyConfig(vocab_size=VOCAB_SIZE, d_model=32, n_heads=4,
                         n_layers=2, max_seq_len=16, dropout=0.0)
    model = RuzeyLanguageModel(config)
    x = torch.randint(0, VOCAB_SIZE, (2, 8))
    logits, loss = model(x, x)
    assert logits.shape == (2, 8, VOCAB_SIZE)
    assert loss is not None and torch.isfinite(loss)


def test_split_and_batch_shapes():
    tokenizer = ByteTokenizer()
    train_ids, val_ids = split_token_ids("RUZEY AI " * 100, tokenizer, 0.1)
    assert train_ids and val_ids
    batcher = TokenBatcher(train_ids, block_size=8)
    x, y = batcher.get_batch(3)
    assert x.shape == (3, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_generation_returns_text():
    config = RuzeyConfig(vocab_size=VOCAB_SIZE, d_model=32, n_heads=4,
                         n_layers=1, max_seq_len=16, dropout=0.0)
    model = RuzeyLanguageModel(config)
    result = generate(model, ByteTokenizer(), "Hi", max_new_tokens=3, top_k=10)
    assert isinstance(result, str)
    assert result.startswith("Hi")
