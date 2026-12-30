"""The features must never use the future: checked by brute force and by corrupting future data."""
import numpy as np
import pandas as pd
import pytest

from smarteta.context import MIN_COUNT, TRAFFIC, TrafficGrid, log_ratio, weather_features
from smarteta.features import fit_pair_stats, usual_minutes


@pytest.fixture
def world(zones):
    rng = np.random.default_rng(0)
    n = 6000
    trips = pd.DataFrame({
        "pickup_datetime": pd.Timestamp("2024-03-01") + pd.to_timedelta(rng.integers(0, 86400, n), unit="s"),
        "PULocationID": rng.choice([2, 3, 4], n, p=[.02, .95, .03]), "DOLocationID": rng.integers(2, 5, n),
        "duration_min": rng.integers(120, 3000, n) / 60})
    usual = usual_minutes(fit_pair_stats(trips))
    req = trips.sample(150, random_state=1).reset_index(drop=True)
    return zones, trips, usual, req


def lookup(zones, trips, usual, req):
    grid = TrafficGrid("2024-02-29", "2024-03-03", zones)
    grid.add(trips, usual)
    return grid.lookup(req)


def test_traffic_matches_brute_force(world):
    zones, trips, usual, req = world
    got = lookup(*world)
    y = log_ratio(trips, usual)
    end = trips["pickup_datetime"] + pd.to_timedelta((trips["duration_min"] * 60).round(), unit="s")
    boro = zones.set_index("LocationID")["Borough"]
    pairs = trips["PULocationID"].map(boro) + trips["DOLocationID"].map(boro)
    for i, r in req.iterrows():
        g = r["pickup_datetime"].floor("5min")
        recent = (end < g) & (end >= g - pd.Timedelta("30min")) & np.isfinite(y)
        zone, city = recent & (trips["PULocationID"] == r["PULocationID"]), recent
        assert got["traffic_city_30"][i] == pytest.approx(y[city].mean() if city.sum() >= MIN_COUNT else np.nan, abs=1e-5, nan_ok=True)
        if zone.sum() >= MIN_COUNT:
            assert got["traffic_level"][i] == 0 and got["traffic_30"][i] == pytest.approx(y[zone].mean(), abs=1e-5)
        else:
            assert got["traffic_level"][i] > 0
            pair = recent & (pairs == boro[r["PULocationID"]] + boro[r["DOLocationID"]])
            if pair.sum() >= MIN_COUNT:
                assert got["traffic_level"][i] == 1 and got["traffic_30"][i] == pytest.approx(y[pair].mean(), abs=1e-5)
    assert set(got["traffic_level"]) >= {0.0, 1.0}     # the fallback path really ran


def test_traffic_ignores_trips_that_have_not_ended(world):
    zones, trips, usual, req = world
    before = lookup(*world)
    end = trips["pickup_datetime"] + pd.to_timedelta(trips["duration_min"], unit="min")
    for i in range(0, 150, 15):
        g = req["pickup_datetime"][i].floor("5min")
        broken = trips.copy()
        future = end >= g
        broken.loc[future, "duration_min"] = (broken["duration_min"] + 100)[future]   # still ends after g
        after = lookup(zones, broken, usual, req.iloc[[i]].reset_index(drop=True))
        pd.testing.assert_series_equal(after.loc[0, TRAFFIC], before.loc[i, TRAFFIC], check_names=False, atol=1e-5)


def test_weather_uses_only_published_and_fresh_reports():
    w = pd.DataFrame({"station": "JFK", "observed_at": pd.to_datetime(["2024-03-01 08:51", "2024-03-01 09:51"]),
                      "temp_c": [1.0, 2.0], "wind_ms": 0.0, "visibility_km": 16.0, "precip_mm": 0.0})
    w["available_at"] = w["observed_at"] + pd.Timedelta("10min")
    times = ["2024-03-01 13:30", "2024-03-01 10:00", "2024-03-01 10:01"]       # unsorted on purpose
    f = weather_features(pd.DataFrame({"pickup_datetime": pd.to_datetime(times), "PULocationID": 132}), w)
    assert np.isnan(f["temp_c"][0])                       # newest report is over 3 hours old
    assert f["temp_c"].tolist()[1:] == [1.0, 2.0]         # 09:51 report is usable from 10:01, not 10:00
    assert f["weather_age_min"].tolist()[1:] == [69.0, 10.0]
