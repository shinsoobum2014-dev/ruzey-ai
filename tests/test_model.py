import torch
from ruzey.model import RuzeyConfig, RuzeyLanguageModel
from ruzey.tokenizer import ByteTokenizer, VOCAB_SIZE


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
