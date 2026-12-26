# RUZEY AI

**Independent language-model research project — version 0.2.0**

RUZEY AI is an experimental decoder-only Transformer language model built from random initialization with PyTorch. It does not load a pretrained language model, call Ollama, or depend on a hosted LLM API.

## Current capabilities
- Lossless UTF-8 byte tokenizer (259 token IDs; not BPE)
- Decoder-only causal Transformer with tied token/output embeddings
- Efficient causal attention through PyTorch SDPA
- Recursive UTF-8 text corpus loading
- Train/validation split and validation-loss measurement
- Gradient clipping and AdamW optimizer
- Checkpoint saving and optional training resume
- Temperature, top-k, and repetition-penalty sampling
- Interactive terminal chat with a short rolling conversation context
- Local FastAPI endpoints: /, /health, /generate
- Unit tests for tokenizer, model, batching, and generation

## Requirements
- Python 3.10+
- PyTorch 2.2+
- Windows, Linux, or macOS
- CPU supported; CUDA is optional

## Windows setup
Open PowerShell in the project folder:

    py -3.11 -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt

If PowerShell blocks activation, run this once in the current terminal:

    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

Then activate the environment again.

## Add training data
Put UTF-8 .txt files inside data/raw/ (subfolders are also scanned). Use text you own, wrote, or have permission to use. Avoid personal information, passwords, private messages, and confidential documents.

The included example.txt is only a pipeline smoke-test corpus. It is far too small to teach a useful assistant.

## Verify the installation
    python -m pytest -q

## Train from scratch
    python train.py --steps 5

After confirming that works, try a longer run:

    python train.py --steps 1000

Continue a previous run:

    python train.py --resume --steps 500

Choose CPU explicitly:

    python train.py --device cpu --steps 20

Training steps are additional steps when using --resume. The latest checkpoint is saved to checkpoints/ruzey_latest.pt. The best validation checkpoint is saved separately to checkpoints/ruzey_best.pt.

## Evaluate a checkpoint
    python evaluate.py --batches 20

This reports validation loss and byte-level perplexity. Perplexity values from byte tokenization are not directly comparable with models using word or subword tokenizers.

## Environment diagnostics
    python diagnostics.py

This prints the Python/PyTorch versions and whether CUDA is available. An AMD integrated GPU is not automatically usable through CUDA.

## Chat
    python chat.py

Commands inside chat:
- /clear — clear the short conversation context
- /help — show commands
- /exit — quit

The model must be trained first. A model trained on a tiny example corpus will produce poor or nonsensical output; this is expected.

## Local API
    uvicorn api.server:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000/docs to inspect the API. The server is intended for local development only. Do not expose it to the public internet without authentication, rate limiting, TLS, and a security review.

## Project structure
- ruzey/tokenizer.py — byte tokenizer
- ruzey/model.py — Transformer architecture
- ruzey/data.py — corpus loading, splitting, batches
- ruzey/training.py — training, evaluation, checkpoints
- ruzey/generation.py — text generation
- train.py — training command
- evaluate.py — validation evaluation
- diagnostics.py — environment and device report
- CHANGELOG.md — version history
- chat.py — terminal chat
- api/server.py — local API
- config/config.json — model and training settings
- tests/ — automated tests

## Important limitations
This is a small research prototype, not a production LLM. It has not been pretrained on a large corpus or instruction-tuned. Byte tokenization is simple but inefficient for Korean because one Hangul character occupies multiple UTF-8 bytes. A capable Korean assistant requires a much larger, carefully licensed corpus, a better tokenizer, extensive compute, instruction tuning, and rigorous evaluation.

RUZEY AI is not legal counsel and must not be used to make legal decisions or handle real client matters. Any future legal-domain output must be reviewed by a qualified human professional.
