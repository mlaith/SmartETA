import numpy as np
import pandas as pd

from smarteta.features import FEATURE_COLUMNS, build_features, fit_pair_stats, time_features
from smarteta.models import GlobalMedian, PairHourMedian


def test_time_features_weekend_and_holiday():
    ts = pd.Series(pd.to_datetime(["2024-07-04 08:15", "2024-07-06 23:59", "2024-07-08 00:00"]))
    f = time_features(ts)
    assert f["is_holiday"].tolist() == [1, 0, 0]      # July 4th
    assert f["is_weekend"].tolist() == [0, 1, 0]      # Saturday
    assert f["hour"].tolist() == [8, 23, 0]
    assert f["minute_of_day"].tolist() == [495, 1439, 0]


def test_build_features_uses_only_train_stats(zones, train_df):
    stats = fit_pair_stats(train_df, min_count=5)
    req = pd.DataFrame({"PULocationID": [3, 1], "DOLocationID": [4, 2],
                        "pickup_datetime": pd.to_datetime(["2024-09-01 10:00", "2024-09-01 10:00"])})
    f = build_features(req, zones, stats)
    assert list(f.columns) == FEATURE_COLUMNS
    assert len(f) == 2
    assert f.loc[0, "pu_borough"] == "Manhattan" and f.loc[1, "pu_borough"] == "EWR"
    assert f.loc[0, "pair_count"] > 0
    assert np.isnan(f.loc[1, "pair_median"]) and f.loc[1, "pair_count"] == 0   # unseen pair


def test_pair_hour_baseline_falls_back(zones, train_df):
    stats = fit_pair_stats(train_df, min_count=5)
    req = pd.DataFrame({"PULocationID": [3, 1], "DOLocationID": [4, 2],
                        "pickup_datetime": pd.to_datetime(["2024-09-01 10:00", "2024-09-01 10:00"])})
    pred = PairHourMedian(zones, stats).predict(req)
    assert pred[1] == stats["global_median"]            # unseen pair -> global
    assert 5 <= pred[0] <= 12
    assert (GlobalMedian(zones, stats).predict(req) == stats["global_median"]).all()
