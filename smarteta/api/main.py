"""FastAPI service: POST /predict returns the expected trip duration, an 80% range and the arrival time.

Live weather and traffic come from Redis (REDIS_URL). Without them the model still answers, from route and time alone.
"""
import json
import os
import sys
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import redis
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, field_validator

from smarteta.config import MODELS
from smarteta.context import LEVELS
from smarteta.online import OnlineStore

STATIC = Path(__file__).with_name("static")
MODEL_DIR = Path(os.environ.get("SMARTETA_MODEL_DIR", MODELS / "serving"))

app = FastAPI(title="SmartETA", version="0.3.0")
_state: dict = {}
NYC = ZoneInfo("America/New_York")

# The _count series of this histogram also gives throughput and the error rate.
LATENCY = Histogram("smarteta_request_seconds", "Request latency by route and status", ["route", "status"],
                    buckets=(.005, .01, .02, .03, .05, .075, .1, .15, .25, .5, 1, 2.5))
PREDICTED = Histogram("smarteta_predicted_minutes", "Distribution of served ETAs",
                      buckets=(5, 10, 15, 20, 30, 45, 60, 90, 180))
LIVE = Counter("smarteta_live_features_total", "Where the live inputs of each prediction came from", ["kind", "source"])
WEATHER_AGE = Histogram("smarteta_weather_age_minutes", "Age of the weather report used",
                        buckets=(15, 30, 45, 60, 75, 90, 120, 180))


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
    pickup_datetime: datetime = Field(..., description="Planned pickup time; NYC local time unless it has a UTC offset")

    @field_validator("pickup_datetime")
    @classmethod
    def plausible_year(cls, t: datetime) -> datetime:
        if not 2000 <= t.year <= 2100:      # extreme dates overflow the time arithmetic
            raise ValueError("pickup_datetime must be between 2000 and 2100")
        return t


class TripResponse(BaseModel):
    prediction_id: str = Field(description="Same id as in the service log, to match the prediction with the real duration later")
    eta_minutes: float
    low_minutes: float = Field(description="80% of trips should fall between low and high")
    high_minutes: float
    arrival_time: datetime
    model: str
    model_version: str
    traffic_source: str = Field(description="zone, borough_pair or city; none = no live traffic used")
    weather_used: bool


def get_model():
    if "model" not in _state:
        path = MODEL_DIR / "model.joblib"
        if not path.exists():
            raise HTTPException(503, f"model file not found: {path}")
        model = joblib.load(path)
        if url := os.environ.get("REDIS_URL"):
            # Short timeouts: a slow Redis must cost accuracy, not availability.
            client = redis.Redis.from_url(url, socket_timeout=0.1, socket_connect_timeout=0.1)
            _state["store"] = OnlineStore(client, model.zones, model.stats)
        for m in filter(None, (model, getattr(model, "fallback", None))):
            m.predict_one(1, 1, datetime(2024, 1, 1), {})   # build lookup tables now, not in the first user request
        _state["model"] = model   # last: its presence means everything above is ready
    return _state["model"]


@app.get("/health")
def health():
    # get_model raises 503 when there is no model, so Kubernetes keeps the pod out of rotation.
    return {"status": "ok", "model": get_model().name}


@app.get("/", include_in_schema=False)
def demo_page():
    return FileResponse(STATIC / "index.html")


@app.get("/zones.json", include_in_schema=False)
def zones():
    return FileResponse(STATIC / "zones.json")


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def live_features(pu: int, do: int, when: datetime) -> dict:
    if "store" not in _state:
        return {}
    try:
        return _state["store"].features(pu, do, when)
    except redis.RedisError:
        LIVE.labels("redis", "error").inc()
        return {}


@app.post("/predict", response_model=TripResponse)
def predict(req: TripRequest):
    m = get_model()
    when = req.pickup_datetime
    if when.tzinfo:
        when = when.astimezone(NYC).replace(tzinfo=None)
    live = live_features(req.pickup_zone, req.dropoff_zone, when)
    source = [*LEVELS, "none"][int(live.get("traffic_level", len(LEVELS)))]
    if source == "none" and hasattr(m, "fallback"):
        m = m.fallback
    low, eta, high = m.predict_one(req.pickup_zone, req.dropoff_zone, when, live)
    age = live.get("weather_age_min", float("nan"))
    LIVE.labels("traffic", source).inc()
    LIVE.labels("weather", "station" if age == age else "none").inc()   # NaN is not equal to itself
    if age == age:
        WEATHER_AGE.observe(age)
    PREDICTED.observe(eta)
    answer = TripResponse(prediction_id=uuid.uuid4().hex, eta_minutes=round(eta, 2), low_minutes=round(low, 2), high_minutes=round(high, 2),
                        arrival_time=req.pickup_datetime + timedelta(minutes=round(eta, 2)), model=m.name,
                        model_version=getattr(m, "version", "unknown"),
                        traffic_source=source, weather_used=age == age and "weather_age_min" in m.extra)
    # One JSON line per prediction. No client address: a route and a time are already sensitive enough.
    # A single write: print() sends the line break separately, so parallel requests could share a line.
    sys.stdout.write(json.dumps({"pickup_zone": req.pickup_zone, "dropoff_zone": req.dropoff_zone, "pickup_datetime": when.isoformat(),
                      "traffic_30": live.get("traffic_30") if source != "none" else None, **answer.model_dump(mode="json")}) + "\n")
    sys.stdout.flush()
    return answer
