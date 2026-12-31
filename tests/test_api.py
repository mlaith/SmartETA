import json
from datetime import datetime

import fakeredis
import joblib
import pandas as pd
import pytest
import redis
from fastapi.testclient import TestClient

from smarteta.context import TRAFFIC, WEATHER
from smarteta.features import fit_pair_stats
from smarteta.models import LightGBMETA
from smarteta.online import OnlineStore

TRIP = {"pickup_zone": 3, "dropoff_zone": 4, "pickup_datetime": "2024-09-01T10:02:00"}


@pytest.fixture
def client(tmp_path, monkeypatch, zones, train_df):
    # Train a tiny model so the API test never needs the real data.
    params = {"n_estimators": 5, "num_leaves": 4, "min_child_samples": 5}
    model = LightGBMETA(zones, fit_pair_stats(train_df), params, extra=WEATHER + TRAFFIC)
    model.fit(train_df).fit_interval(train_df, train_df)
    model.fallback = LightGBMETA(zones, model.stats, params, "plain").fit(train_df).fit_interval(train_df, train_df)
    model.version, model.fallback.version = "main-v1", "plain-v1"
    joblib.dump(model, tmp_path / "model.joblib")
    import smarteta.api.main as api
    monkeypatch.setattr(api, "MODEL_DIR", tmp_path)
    monkeypatch.delenv("REDIS_URL", raising=False)
    api._state.clear()
    return TestClient(api.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "model": "lightgbm"}


def test_health_fails_without_model(client, tmp_path):
    (tmp_path / "model.joblib").unlink()
    assert client.get("/health").status_code == 503


def test_predict_without_live_data(client, capsys):
    r = client.post("/predict", json=TRIP)
    assert r.status_code == 200
    body, logged = r.json(), json.loads(capsys.readouterr().out.splitlines()[-1])
    assert body.items() <= logged.items() and logged["pickup_zone"] == 3 and "client" not in logged
    assert 1 <= body["low_minutes"] <= body["eta_minutes"] <= body["high_minutes"] <= 180
    assert body["arrival_time"].startswith("2024-09-01T10:") and body["model_version"] == "plain-v1"
    assert body["traffic_source"] == "none" and body["weather_used"] is False and body["model"] == "plain"


def test_predict_uses_live_data_and_survives_redis_failure(client):
    import smarteta.api.main as api
    client.get("/health")                                   # loads the model
    m, r = api._state["model"], fakeredis.FakeRedis()
    store = api._state["store"] = OnlineStore(r, m.zones, m.stats)
    store.put_bucket(datetime(2024, 9, 1, 9, 55), pd.DataFrame({
        "PULocationID": [3] * 12, "DOLocationID": 4, "duration_min": 15.0, "pickup_datetime": pd.Timestamp("2024-09-01 09:40")}))
    store.add_weather(store.station[3], datetime(2024, 9, 1, 9, 51), datetime(2024, 9, 1, 10, 1),
                      {"temp_c": 20.0, "wind_ms": 3.0, "visibility_km": 16.0, "precip_mm": 0.0})
    body = client.post("/predict", json=TRIP).json()
    assert body["traffic_source"] == "zone" and body["weather_used"] is True and body["model"] == "lightgbm"

    # The same moment written in UTC must not be read as New York time.
    utc = client.post("/predict", json=TRIP | {"pickup_datetime": "2024-09-01T14:02:00Z"}).json()
    assert utc["eta_minutes"] == body["eta_minutes"] and utc["traffic_source"] == "zone"

    def broken(*a, **k):
        raise redis.ConnectionError
    store.features = broken
    r = client.post("/predict", json=TRIP)
    assert r.status_code == 200 and r.json()["traffic_source"] == "none" and r.json()["model"] == "plain"


def test_demo_page_offers_every_zone(client):
    assert "SmartETA" in client.get("/").text
    zones = client.get("/zones.json").json()["zones"]
    assert [z["id"] for z in zones] == list(range(1, 264)) and all(z["name"] and z["path"] for z in zones)


def test_metrics_count_requests_by_route_and_status(client):
    client.post("/predict", json={"pickup_zone": 999})
    client.get("/no/such/page")
    text = client.get("/metrics").text
    assert 'smarteta_request_seconds_count{route="/predict",status="422"}' in text
    assert 'route="unmatched",status="404"' in text and "no/such" not in text


@pytest.mark.parametrize("bad", [
    {"pickup_zone": 264, "dropoff_zone": 4, "pickup_datetime": "2024-09-01T10:00:00"},
    {"pickup_zone": 3, "dropoff_zone": 4},
    {"pickup_zone": 3, "dropoff_zone": 4, "pickup_datetime": "not a date"},
    {"pickup_zone": 3, "dropoff_zone": 4, "pickup_datetime": "9999-12-31T23:59:00"},
    {"pickup_zone": 3, "dropoff_zone": 4, "pickup_datetime": "0001-01-01T00:00:00Z"},
])
def test_predict_rejects_bad_input(client, bad):
    assert client.post("/predict", json=bad).status_code == 422
