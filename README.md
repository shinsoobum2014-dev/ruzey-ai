# RUZEY AI

**Independent language-model research project — version 0.1.0**

RUZEY AI is an experimental decoder-only Transformer language model implemented from scratch with PyTorch. It does not download or call a pretrained language model, Ollama, or a hosted LLM API.

> This is a learning/research prototype, not a production-grade assistant. A randomly initialized model will not produce useful language until trained on a sufficiently large, clean dataset.

## Features
- UTF-8 byte tokenizer (vocabulary size 259; 3 reserved tokens)
- Decoder-only causal Transformer with learned positional embeddings
- Next-token training on plain-text files
- Checkpoint saving and loading
- Temperature / top-k sampling
- Interactive terminal chat
- FastAPI inference endpoint
- Basic unit tests

## Requirements
- Python 3.10+
- PyTorch
- Windows, Linux, or macOS
- CPU supported; CUDA is optional

## Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Prepare training data
Put UTF-8 `.txt` files in `data/raw/`. Use text that you have permission to use. Do not place private client information, passwords, or sensitive personal data in training files.

## Train from scratch
```powershell
python train.py --steps 1000
```
The default configuration is deliberately small for CPU experimentation. Training quality depends heavily on the amount and quality of data. Start with a small step count to verify the pipeline.

## Chat
```powershell
python chat.py
```
The chat command loads `checkpoints/ruzey_latest.pt`. Train a checkpoint first.

## API
```powershell
uvicorn api.server:app --reload
```
Open `http://127.0.0.1:8000/docs` for the local API documentation.

## Project layout
- `ruzey/tokenizer.py`: byte tokenizer
- `ruzey/model.py`: Transformer architecture
- `ruzey/data.py`: text dataset
- `ruzey/training.py`: training loop and checkpointing
- `ruzey/generation.py`: autoregressive generation
- `train.py`, `chat.py`: command-line entry points
- `api/server.py`: local HTTP API
- `tests/`: basic tests

## Roadmap
1. 0.1.0 — minimal from-scratch model and training pipeline
2. 0.2.0 — tokenizer evaluation, validation split, resumable training, metrics
3. 0.3.0 — conversation formatting and instruction fine-tuning
4. 0.4.0 — memory and permission-limited agent tools
5. 1.0.0 — deployment hardening, monitoring, safety and evaluation

## Safety and limitations
RUZEY AI is not legal counsel and must not be used to make legal decisions or handle real client matters. Any future legal-domain output must be reviewed by a qualified human professional. Do not expose the development API to the public internet without authentication, rate limits, TLS, and security review.
