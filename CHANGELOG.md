# Changelog

## 0.2.0
- Added train/validation corpus splitting.
- Added validation-loss estimation during training.
- Added resumable training from checkpoints.
- Added vectorized token batch sampling.
- Added repetition penalty and EOS stopping during generation.
- Added short rolling chat context and /clear command.
- Updated local API lifecycle and request validation.
- Expanded unit tests and documentation.
- Added standalone evaluation and environment diagnostics commands.

## 0.1.0
- Initial byte tokenizer and decoder-only Transformer.
- Basic next-token training and checkpoint saving.
- Terminal generation and local FastAPI endpoint.
