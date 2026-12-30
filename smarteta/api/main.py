"""FastAPI service: POST /predict returns the expected trip duration in minutes."""
import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Histogram, generate_latest
from pydantic import BaseModel, Field

from smarteta.config import MODELS

MODEL_DIR = Path(os.environ.get("SMARTETA_MODEL_DIR", MODELS / "best"))

app = FastAPI(title="SmartETA", version="0.2.0")
_state: dict = {}

# The _count series of this histogram also gives throughput and the error rate.
LATENCY = Histogram("smarteta_request_seconds", "Request latency by route and status", ["route", "status"],
                    buckets=(.005, .01, .02, .03, .05, .075, .1, .15, .25, .5, 1, 2.5))
PREDICTED = Histogram("smarteta_predicted_minutes", "Distribution of served ETAs",
                      buckets=(5, 10, 15, 20, 30, 45, 60, 90, 180))


@app.middleware("http")
async def measure(request: Request, call_next):
    start, status = time.perf_counter(), 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        # Use the matched route, not the raw URL, so random paths cannot create endless metric labels.
        route = getattr(request.scope.get("route"), "path", "unmatched")
        LATENCY.labels(route, status).observe(time.perf_counter() - start)


class TripRequest(BaseModel):
    pickup_zone: int = Field(..., ge=1, le=263, description="TLC pickup LocationID (1-263)")
    dropoff_zone: int = Field(..., ge=1, le=263, description="TLC dropoff LocationID (1-263)")
    pickup_datetime: datetime = Field(..., description="Planned pickup time, NYC local time")


class TripResponse(BaseModel):
    eta_minutes: float
    arrival_time: datetime
    model: str
    model_version: str


def get_model():
    if "model" not in _state:
        path = MODEL_DIR / "model.joblib"
        if not path.exists():
            raise HTTPException(503, f"model file not found: {path}")
        _state["model"] = joblib.load(path)
        meta = MODEL_DIR / "model.json"
        _state["meta"] = json.loads(meta.read_text()) if meta.exists() else {}
    return _state["model"]


@app.get("/health")
def health():
    # get_model raises 503 when there is no model, so Kubernetes keeps the pod out of rotation.
    return {"status": "ok", "model": get_model().name}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=TripResponse)
def predict(req: TripRequest):
    m = get_model()
    df = pd.DataFrame({"PULocationID": [req.pickup_zone], "DOLocationID": [req.dropoff_zone],
                       "pickup_datetime": [pd.Timestamp(req.pickup_datetime).tz_localize(None)]})
    eta = round(float(m.predict(df)[0]), 2)
    PREDICTED.observe(eta)
    return TripResponse(eta_minutes=eta, arrival_time=req.pickup_datetime + timedelta(minutes=eta), model=m.name,
                        model_version=_state["meta"].get("mlflow_run_id", "unknown")[:8])
