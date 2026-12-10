"""Models. Every model takes raw booking requests (PULocationID, DOLocationID,
pickup_datetime) and returns minutes, so the API can serve any of them the same way."""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from smarteta.config import TARGET
from smarteta.features import CATEGORICAL, build_features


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

    def __init__(self, zones, stats, params: dict):
        super().__init__(zones, stats)
        self.params = dict(params)
        self.boroughs = sorted(zones["Borough"].fillna("Unknown").unique().tolist() + ["Unknown"])

    def _prep(self, req):
        f = self.features(req)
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

    def predict(self, req):
        return np.clip(self.model.predict(self._prep(req)), 1, 180)
