from pathlib import Path
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from agent import Source, run
from evidence import RECORDS, baseline, evidence

app = FastAPI(title="PayLens", version="0.1.0")


class Request(BaseModel):
    question: str = Field(min_length=3, max_length=400)


def check(tx):
    if tx not in RECORDS:
        raise HTTPException(404, "Unknown checkout")


@app.get("/transactions")
def transactions():
    return list(RECORDS)


@app.get("/transactions/{tx}/events/{source}")
def events(tx: str, source: Source):
    check(tx)
    return evidence(tx, source)


@app.get("/transactions/{tx}/baseline")
def review(tx: str):
    check(tx)
    return baseline(tx)


@app.post("/transactions/{tx}/investigate")
def investigate(tx: str, request: Request):
    check(tx)
    if not os.getenv("GROQ_API_KEY"):
        raise HTTPException(503, "Set GROQ_API_KEY locally and restart the API for live mode.")
    try:
        # In-process API adapter. The model cannot select a different transaction.
        return run(request.question, lambda source: events(tx, source),
                   os.getenv("RETRIEVAL_MODE", "hybrid" if Path(__file__).with_name(".cache").joinpath("model", "model.onnx").exists() else "keyword"))
    except Exception as exc:
        raise HTTPException(502, f"Investigation stopped ({type(exc).__name__}). Check provider quota or model setup.") from None
