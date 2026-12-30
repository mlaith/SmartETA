"""Models. Every model takes raw booking requests (PULocationID, DOLocationID,
pickup_datetime) and returns minutes, so the API can serve any of them the same way."""
from datetime import datetime

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from smarteta.config import TARGET
from smarteta.features import CATEGORICAL, _holiday_dates, build_features


class BaseETA:
    name = "base"

    def __init__(self, zones: pd.DataFrame, stats: dict):
        self.zones, self.stats = zones, stats

    def features(self, req: pd.DataFrame) -> pd.DataFrame:
        return build_features(req, self.zones, self.stats)

    def fit(self, train: pd.DataFrame):
        return self

    def predict(self, req: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


class GlobalMedian(BaseETA):
    """Always predicts the median train trip duration."""
    name = "global_median"

    def predict(self, req):
        return np.full(len(req), self.stats["global_median"])


class PairHourMedian(BaseETA):
    """Median of (pickup zone, dropoff zone, hour) in train; falls back to the
    zone-pair median, then to the global median when a cell is too rare."""
    name = "pair_hour_median"

    def predict(self, req):
        f = self.features(req)
        return (f["pair_hour_median"].fillna(f["pair_median"])
                .fillna(self.stats["global_median"]).to_numpy())


class RidgeETA(BaseETA):
    """Linear model: one-hot zones/boroughs/hour/day + scaled pair statistics."""
    name = "ridge"
    onehot = CATEGORICAL + ["hour", "dow", "month"]
    numeric = ["is_weekend", "is_holiday", "same_zone", "pair_median", "pair_hour_median",
               "pu_median", "do_median", "log_pair_count"]

    def __init__(self, zones, stats, alpha=1.0):
        super().__init__(zones, stats)
        self.alpha = alpha

    def _prep(self, req):
        f = self.features(req)
        g = self.stats["global_median"]
        f["pair_median"] = f["pair_median"].fillna(g)
        f["pair_hour_median"] = f["pair_hour_median"].fillna(f["pair_median"])
        f["pu_median"] = f["pu_median"].fillna(g)
        f["do_median"] = f["do_median"].fillna(g)
        f["log_pair_count"] = np.log1p(f["pair_count"])
        for c in CATEGORICAL:
            f[c] = f[c].astype(str)
        return f[self.onehot + self.numeric]

    def fit(self, train):
        ct = ColumnTransformer([
            ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=20), self.onehot),
            ("num", StandardScaler(), self.numeric)])
        self.pipe = make_pipeline(ct, Ridge(alpha=self.alpha))
        self.pipe.fit(self._prep(train), train[TARGET].to_numpy())
        return self

    def predict(self, req):
        return np.clip(self.pipe.predict(self._prep(req)), 1, 180)


class LightGBMETA(BaseETA):
    """Gradient-boosted trees; zones and boroughs are native categorical features."""
    name = "lightgbm"

    def __init__(self, zones, stats, params: dict, name: str = "lightgbm", extra: list[str] = ()):
        """extra: weather/traffic columns expected in the request table; any that are absent count as missing."""
        super().__init__(zones, stats)
        self.params, self.name, self.extra = dict(params), name, list(extra)
        self.boroughs = sorted(zones["Borough"].fillna("Unknown").unique().tolist() + ["Unknown"])

    def _prep(self, req):
        f = self.features(req)
        for c in self.extra:
            f[c] = req[c].to_numpy(dtype="float32") if c in req else np.float32("nan")
        f["PULocationID"] = pd.Categorical(f["PULocationID"], categories=range(1, 264))
        f["DOLocationID"] = pd.Categorical(f["DOLocationID"], categories=range(1, 264))
        for c in ("pu_borough", "do_borough"):
            f[c] = pd.Categorical(f[c], categories=sorted(set(self.boroughs)))
        return f

    def fit(self, train, valid=None):
        p = dict(self.params)
        seed = p.pop("seed", 42)
        self.model = LGBMRegressor(random_state=seed, verbose=-1, **p)
        self.model.fit(self._prep(train), train[TARGET].to_numpy())
        return self

    def fit_interval(self, train, calibration, coverage=0.8):
        """Quantile models plus a margin set on held-out data so that `coverage` of trips fall inside (CQR).

        Each pickup borough gets its own margin: a single one leaves rare outer-borough trips under-covered.
        """
        p, x, y = dict(self.params), self._prep(train), train[TARGET].to_numpy()
        seed, tail = p.pop("seed", 42), (1 - coverage) / 2
        p["objective"] = "quantile"
        self.low, self.high = (LGBMRegressor(random_state=seed, verbose=-1, **p, alpha=a).fit(x, y)
                               for a in (tail, 1 - tail))
        x, y = self._prep(calibration), calibration[TARGET].to_numpy()
        miss = np.maximum(self.low.predict(x) - y, y - self.high.predict(x))
        self.margins = np.full(266, np.quantile(miss, coverage))      # by pickup zone; default for tiny boroughs
        boro = calibration["PULocationID"].map(self.zones.set_index("LocationID")["Borough"]).to_numpy()
        for b, zone_ids in self.zones.groupby("Borough")["LocationID"]:
            if (boro == b).sum() >= 500:
                self.margins[zone_ids] = np.quantile(miss[boro == b], coverage)
        return self

    def predict_interval(self, req):
        """(low, eta, high) in minutes, always in that order."""
        x = self._prep(req)
        eta, margin = np.clip(self.model.predict(x), 1, 180), self.margins[req["PULocationID"]]
        return (np.clip(np.minimum(self.low.predict(x) - margin, eta), 1, 180), eta,
                np.clip(np.maximum(self.high.predict(x) + margin, eta), 1, 180))

    def predict(self, req):
        return np.clip(self.model.predict(self._prep(req)), 1, 180)

    def _lookups(self) -> dict:
        boro_code = {b: i for i, b in enumerate(sorted(set(self.boroughs)))}
        boro = self.zones.set_index("LocationID")["Borough"].fillna("Unknown")
        s = self.stats
        return {"boro": {z: boro_code[b] for z, b in boro.items()},
                "pair": {(p, d): (m, n) for p, d, m, n in s["pair"].itertuples(index=False)},
                "pair_hour": {(p, d, h): m for p, d, h, m in s["pair_hour"].itertuples(index=False)},
                "pu": dict(s["pu"].itertuples(index=False)), "do": dict(s["do"].itertuples(index=False))}

    def predict_one(self, pu: int, do: int, when: datetime, live: dict) -> tuple[float, float, float]:
        """Same result as predict_interval for a single trip, using dictionaries instead of pandas joins."""
        if not hasattr(self, "_one"):
            self._one = self._lookups()
        t, nan, holiday = self._one, float("nan"), pd.Timestamp(when.date()) in _holiday_dates((when.year,))
        median, count = t["pair"].get((pu, do), (nan, 0))
        # Order must match FEATURE_COLUMNS + extra; categories are passed as their codes. Checked by a test.
        x = np.array([[pu - 1, do - 1, t["boro"][pu], t["boro"][do], when.hour, when.hour * 60 + when.minute,
                       when.weekday(), when.month, when.weekday() >= 5, holiday, pu == do, median, count,
                       t["pair_hour"].get((pu, do, when.hour), nan), t["pu"].get(pu, nan), t["do"].get(do, nan),
                       *(live.get(c, nan) for c in self.extra)]], dtype="float64")
        eta, low, high = (float(m.booster_.predict(x, num_threads=1)[0]) for m in (self.model, self.low, self.high))
        eta, margin = min(max(eta, 1), 180), float(self.margins[pu])
        return (min(max(min(low - margin, eta), 1), 180), eta, min(max(high + margin, eta, 1), 180))
