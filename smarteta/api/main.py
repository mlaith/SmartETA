"""FastAPI service: POST /predict returns the expected trip duration in minutes."""
import json
import os
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from smarteta.config import MODELS

MODEL_DIR = Path(os.environ.get("SMARTETA_MODEL_DIR", MODELS / "best"))

app = FastAPI(title="SmartETA", version="0.1.0")
_state: dict = {}


class TripRequest(BaseModel):
    pickup_zone: int = Field(..., ge=1, le=263, description="TLC pickup LocationID (1-263)")
    dropoff_zone: int = Field(..., ge=1, le=263, description="TLC dropoff LocationID (1-263)")
    pickup_datetime: datetime = Field(..., description="Planned pickup time, NYC local time")


class TripResponse(BaseModel):
    eta_minutes: float
    model: str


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
    try:
        m = get_model()
        return {"status": "ok", "model": m.name}
    except HTTPException as e:
        return {"status": "no_model", "detail": e.detail}


@app.post("/predict", response_model=TripResponse)
def predict(req: TripRequest):
    m = get_model()
    df = pd.DataFrame({"PULocationID": [req.pickup_zone], "DOLocationID": [req.dropoff_zone],
                       "pickup_datetime": [pd.Timestamp(req.pickup_datetime).tz_localize(None)]})
    return TripResponse(eta_minutes=round(float(m.predict(df)[0]), 2), model=m.name)
