import joblib
import pytest
from fastapi.testclient import TestClient

from smarteta.features import fit_pair_stats
from smarteta.models import PairHourMedian


@pytest.fixture
def client(tmp_path, monkeypatch, zones, train_df):
    # Train a tiny model so the API test never needs the real data.
    joblib.dump(PairHourMedian(zones, fit_pair_stats(train_df)), tmp_path / "model.joblib")
    import smarteta.api.main as api
    monkeypatch.setattr(api, "MODEL_DIR", tmp_path)
    api._state.clear()
    return TestClient(api.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "model": "pair_hour_median"}


def test_health_fails_without_model(client, tmp_path):
    (tmp_path / "model.joblib").unlink()
    assert client.get("/health").status_code == 503


def test_predict_ok(client):
    r = client.post("/predict", json={"pickup_zone": 3, "dropoff_zone": 4,
                                      "pickup_datetime": "2024-09-01T10:00:00"})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "pair_hour_median" and 1 <= body["eta_minutes"] <= 180
    assert body["arrival_time"].startswith("2024-09-01T10:") and body["model_version"] == "unknown"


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
])
def test_predict_rejects_bad_input(client, bad):
    assert client.post("/predict", json=bad).status_code == 422
