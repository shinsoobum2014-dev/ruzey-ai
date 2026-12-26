"""Local-only development API for RUZEY AI."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ruzey.tokenizer import ByteTokenizer
from ruzey.training import load_checkpoint
from ruzey.generation import generate

MODEL_PATH = Path("checkpoints/ruzey_latest.pt")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = ByteTokenizer()
model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    if MODEL_PATH.exists():
        model, _ = load_checkpoint(str(MODEL_PATH), device)
    yield
    model = None


app = FastAPI(title="RUZEY AI API", version="0.2.0", lifespan=lifespan)


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    max_new_tokens: int = Field(default=100, ge=1, le=256)
    temperature: float = Field(default=0.8, gt=0, le=2)
    top_k: int = Field(default=40, ge=0, le=259)
    repetition_penalty: float = Field(default=1.05, ge=1.0, le=2.0)


@app.get("/")
def root():
    return {"name": "RUZEY AI", "version": "0.2.0", "status": "online"}


@app.get("/health")
def health():
    return {
        "status": "ready" if model is not None else "model_not_trained",
        "device": str(device),
        "checkpoint_exists": MODEL_PATH.exists(),
    }


@app.post("/generate")
def generate_text(request: GenerateRequest):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="No trained checkpoint. Run python train.py first."
        )
    try:
        result = generate(
            model, tokenizer, request.prompt,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
            device=device,
            repetition_penalty=request.repetition_penalty,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    continuation = result[len(request.prompt):] if result.startswith(request.prompt) else result
    return {"text": continuation, "full_text": result, "model": "RUZEY AI 0.2.0"}
