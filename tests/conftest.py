import pandas as pd
import pytest


@pytest.fixture
def zones():
    return pd.DataFrame({"LocationID": [1, 2, 3, 4],
                         "Borough": ["EWR", "Queens", "Manhattan", "Manhattan"],
                         "Zone": ["Newark", "Jamaica Bay", "Midtown", "SoHo"]})


@pytest.fixture
def train_df():
    ts = pd.date_range("2024-01-01 00:00", periods=400, freq="37min")
    return pd.DataFrame({"pickup_datetime": ts,
                         "PULocationID": [3, 4] * 200,
                         "DOLocationID": [4, 3, 3, 4] * 100,
                         "duration_min": [10.0, 12.0, 5.0, 7.0] * 100})
