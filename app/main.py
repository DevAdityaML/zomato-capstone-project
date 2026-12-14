"""FastAPI service for the Zomato Order Intelligence Platform (Part E task 1).

Run from the repository root:
    uvicorn app.main:app --host 127.0.0.1 --port 8000
The two saved pipelines are loaded ONCE at start-up from models/. Each starts with
FunctionTransformer(build_features, kw_args={"freq_counts": ...}), so serving runs exactly the feature code used
in training, with the training-set restaurant counts frozen inside the pipeline (no training-serving skew).
"""
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from mlops.monitoring import Metrics, log_prediction
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_INPUT_COLS, build_features, file_sha256

ETA_PATH = "models/eta_pipeline.joblib"
CANCEL_PATH = "models/cancel_pipeline.joblib"
THRESHOLD_PATH = "models/cancel_threshold.json"
REFUSAL = "I don't have information about that. Please contact support."
STATE = {}


class Order(BaseModel):
    """One order as known at the moment it is placed (the serving feature list follows the Part B leakage register)."""
    restaurant_id: int = Field(ge=1)
    order_ts: datetime
    city: Literal["Mumbai", "Pune", "Bengaluru", "Delhi", "Hyderabad"]
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0)
    distance_km: Optional[float] = Field(default=None, ge=0, le=100)   # missing is allowed: the pipeline imputes it
    rider_load: Optional[float] = Field(default=None, ge=0, le=50)     # missing is allowed: the pipeline imputes it
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class Question(BaseModel):
    message: str = Field(min_length=1, max_length=1000)


def order_frame(order: Order) -> pd.DataFrame:
    """One-row DataFrame with the raw columns in training order (types as in data/*.csv)."""
    row = order.model_dump()
    row["order_ts"] = row["order_ts"].strftime("%Y-%m-%d %H:%M:%S")
    return pd.DataFrame([row])[RAW_INPUT_COLS]


def _version(name, path):
    return f"{name}-{file_sha256(path)[:8]}"


def _first_step_is_build_features(pipe):
    step = pipe.steps[0][1]
    return getattr(step, "func", None) is build_features


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["eta"] = joblib.load(ETA_PATH)
    STATE["cancel"] = joblib.load(CANCEL_PATH)
    with open(THRESHOLD_PATH) as f:
        STATE["cancel_meta"] = json.load(f)
    STATE["threshold"] = float(STATE["cancel_meta"]["threshold"])
    STATE["eta_version"] = _version("eta", ETA_PATH)
    STATE["cancel_version"] = _version("cancel", CANCEL_PATH)
    for key in ("eta", "cancel"):
        assert _first_step_is_build_features(STATE[key]), f"{key} pipeline must start with build_features"
    STATE["metrics"] = Metrics()
    yield
    STATE.clear()


app = FastAPI(title="Zomato Order Intelligence Platform", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def count_errors(request: Request, call_next):
    response = await call_next(request)
    if response.status_code >= 400 and request.url.path.startswith(("/predict", "/support")) and "metrics" in STATE:
        STATE["metrics"].record_error()
    return response


@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence Platform API. See /docs for the endpoints."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        "eta_model": {"name": type(STATE["eta"].steps[-1][1]).__name__, "version": STATE["eta_version"],
                      "file": ETA_PATH},
        "cancel_model": {"name": type(STATE["cancel"].steps[-1][1]).__name__, "version": STATE["cancel_version"],
                         "file": CANCEL_PATH, "threshold": STATE["threshold"]},
        "raw_inputs": RAW_INPUT_COLS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "first_pipeline_step": "build_features (FunctionTransformer with frozen training-set restaurant counts)",
    }


@app.post("/predict/eta")
def predict_eta(order: Order):
    start = time.perf_counter()
    eta = float(STATE["eta"].predict(order_frame(order))[0])
    # Confidence (0.5-1.0): long trips carry more uncertainty, so confidence falls with distance.
    distance = order.distance_km if order.distance_km is not None else 3.0
    confidence = max(0.5, 1.0 - distance / 40.0)
    latency = (time.perf_counter() - start) * 1000
    STATE["metrics"].record("/predict/eta", latency)
    log_prediction("/predict/eta", STATE["eta_version"], round(eta, 3), confidence, latency)
    return {"eta_minutes": eta, "model_version": STATE["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel(order: Order):
    start = time.perf_counter()
    prob = float(STATE["cancel"].predict_proba(order_frame(order))[0, 1])
    flag = int(prob >= STATE["threshold"])
    latency = (time.perf_counter() - start) * 1000
    STATE["metrics"].record("/predict/cancel-risk", latency, flagged=flag)
    log_prediction("/predict/cancel-risk", STATE["cancel_version"], flag, max(prob, 1 - prob), latency)
    return {"cancel_probability": prob, "flag": flag, "threshold": STATE["threshold"],
            "model_version": STATE["cancel_version"]}


@app.post("/support/ask")
def support_ask(question: Question):
    start = time.perf_counter()
    try:
        from app.assistant import ask           # imported lazily: the language and embedding models load on first use
        result = ask(question.message)
    except Exception as exc:                    # e.g. no Chroma store inside the container: refuse, never crash
        result = {"answer": REFUSAL, "refused": True, "sources": [],
                  "guardrails": {"error": f"assistant unavailable: {type(exc).__name__}"}}
    latency = (time.perf_counter() - start) * 1000
    STATE["metrics"].record("/support/ask", latency)
    # Confidence: the top retrieval similarity that the threshold guard compared (0 when blocked before retrieval).
    sim = ((result.get("guardrails") or {}).get("threshold") or {}).get("top_similarity", 0.0)
    log_prediction("/support/ask", "assistant-1.0", "refused" if result["refused"] else "answered", sim, latency)
    return {"answer": result["answer"], "refused": result["refused"], "sources": result["sources"],
            "guardrails": result["guardrails"]}