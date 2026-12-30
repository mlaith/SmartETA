"""Drift and labelled-error calculations used by the replay. Drift (PSI) and real error are kept separate on purpose."""
import numpy as np
import pandas as pd

NUMERIC = ["traffic_30", "temp_c", "hour", "duration_min"]


def _shares(df: pd.DataFrame, col: str, ref: dict) -> list[float]:
    if "edges" in ref:
        counts = np.bincount(np.searchsorted(ref["edges"], df[col].dropna(), side="right"), minlength=len(ref["edges"]) + 1)
    else:
        counts = df[col].value_counts().reindex(ref["values"], fill_value=0).to_numpy()
    return (counts / max(counts.sum(), 1)).tolist()


def make_reference(train: pd.DataFrame) -> dict:
    """Ten bins per numeric column (fewer when values repeat), plus the pickup-borough mix."""
    ref = {c: {"edges": np.unique(train[c].quantile(np.arange(.1, 1, .1))).tolist()} for c in NUMERIC}
    ref["pickup_borough"] = {"values": sorted(train["pickup_borough"].unique().tolist())}
    for c, r in ref.items():
        r["shares"] = _shares(train, c, r)
    return ref


def psi(df: pd.DataFrame, reference: dict) -> dict[str, float]:
    """Population stability index per column: 0 = same distribution as training."""
    out = {}
    for c, r in reference.items():
        p, q = np.clip(r["shares"], 1e-4, None), np.clip(_shares(df, c, r), 1e-4, None)
        out[c] = float(((q - p) * np.log(q / p)).sum())
    return out


def labelled(df: pd.DataFrame) -> dict[str, float]:
    err = df["eta"] - df["duration_min"]
    inside = (df["duration_min"] >= df["low"]) & (df["duration_min"] <= df["high"])
    return {"mae": float(err.abs().mean()), "bias": float(err.mean()), "coverage": float(inside.mean())}
