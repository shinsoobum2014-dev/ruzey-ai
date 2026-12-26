"""Local development API. Keep bound to localhost until secured."""
from __future__ import annotations

from pathlib import Path
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from ruzey.tokenizer import ByteTokenizer
from ruzey.training import load_checkpoint
from ruzey.generation import generate

app = FastAPI(title="RUZEY AI API", version="0.1.0")
model = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = ByteTokenizer()


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=120, ge=1, le=512)
    temperature: float = Field(default=0.8, gt=0, le=2)
    top_k: int = Field(default=40, ge=0, le=259)


@app.on_event("startup")
def load_model():
    global model
    checkpoint_path = Path("checkpoints/ruzey_latest.pt")
    if checkpoint_path.exists():
        model, _ = load_checkpoint(str(checkpoint_path), device)


@app.get("/")
def root():
    return {"name": "RUZEY AI", "version": "0.1.0", "status": "online"}


@app.get("/health")
def health():
    return {"status": "ready" if model is not None else "model_not_trained", "device": str(device)}


@app.post("/generate")
def generate_text(request: GenerateRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="No trained checkpoint. Run train.py first.")
    result = generate(model, tokenizer, request.prompt,
                      max_new_tokens=request.max_new_tokens,
                      temperature=request.temperature, top_k=request.top_k,
                      device=device)
    return {"text": result}
