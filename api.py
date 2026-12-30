from pathlib import Path
import os
import groq
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from agent import Source, run
from evidence import RECORDS, baseline, evidence

app = FastAPI(title="PayLens", version="0.1.2")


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
    except groq.RateLimitError:
        raise HTTPException(429, "Groq rate limit reached. Check your free-tier quota.") from None
    except groq.AuthenticationError:
        raise HTTPException(502, "Groq rejected the key. Check its expiration and restart PayLens Live.") from None
    except groq.BadRequestError as exc:
        # Never forward provider bodies, which can echo user input or generated text.
        detail = "Groq rejected the request. Check the model and tool schema."
        message = str(exc).lower()
        for marker, hint in [
            ("tool_use_failed", "Groq rejected a generated tool call."),
            ("tool_choice", "Groq rejected the tool selection mode."),
            ("decommissioned", "Groq retired the configured model."),
            ("model_not_found", "The configured Groq model is unavailable."),
            ("service_tier", "Groq rejected the requested service tier."),
            ("max_tokens", "Groq rejected the token budget."),
            ("temperature", "Groq rejected the temperature setting."),
            ("schema", "Groq rejected the tool schema."),
        ]:
            if marker in message:
                detail = hint
                break
        raise HTTPException(502, detail) from None
    except Exception as exc:
        raise HTTPException(502, f"Investigation stopped ({type(exc).__name__}). Check API and model configuration.") from None
