import numpy as np
import pandas as pd


def regression_metrics(y_true, y_pred) -> dict:
    err = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    return {"mae": float(err.mean()),
            "rmse": float(np.sqrt(((np.asarray(y_true) - np.asarray(y_pred)) ** 2).mean())),
            "p90_abs_err": float(np.quantile(err, 0.9))}


AIRPORTS = {1, 132, 138}  # Newark, JFK, LaGuardia


def slices(df: pd.DataFrame, zones: pd.DataFrame) -> dict[str, np.ndarray]:
    """Groups in which we compare errors (fairness and conditions)."""
    boro = zones.set_index("LocationID")["Borough"]
    hour = pd.to_datetime(df["pickup_datetime"]).dt.hour
    return {
        "pickup_borough": df["PULocationID"].map(boro).fillna("Unknown").to_numpy(),
        "airport_trip": np.where(df["PULocationID"].isin(AIRPORTS) | df["DOLocationID"].isin(AIRPORTS), "yes", "no"),
        "time_of_day": np.select([hour.between(7, 9), hour.between(16, 19), hour.between(10, 15)],
                                 ["morning rush", "evening rush", "midday"], "night"),
        "rain": np.where(df["precip_mm"].fillna(0) > 0, "yes", "no"),
    }


def mae_by_group(y_true, y_pred, groups) -> dict:
    err = pd.Series(np.abs(np.asarray(y_true) - np.asarray(y_pred)))
    return err.groupby(np.asarray(groups)).mean().round(3).to_dict()


def gate(y, old, new, borough, max_regression: float, min_trips: int) -> dict:
    """Promotion rule: on the same trips the new model must have a lower MAE, and no borough may get
    more than `max_regression` worse. Boroughs with fewer than `min_trips` trips are listed but not judged."""
    err = pd.DataFrame({"borough": np.asarray(borough), "old": np.abs(np.asarray(y) - old), "new": np.abs(np.asarray(y) - new)})
    diff = err["new"] - err["old"]
    out = {"old_mae": round(float(err["old"].mean()), 4), "new_mae": round(float(err["new"].mean()), 4),
           "difference": round(float(diff.mean()), 4), "difference_std_error": round(float(diff.std() / len(diff) ** .5), 4)}
    by = err.groupby("borough").agg(n=("old", "size"), old=("old", "mean"), new=("new", "mean"))
    by["change"] = by["new"] / by["old"] - 1
    judged = by[by["n"] >= min_trips]
    reasons = [] if diff.mean() < 0 else ["overall MAE is not lower"]
    reasons += [f"{b} is {c:.1%} worse" for b, c in judged["change"].items() if c > max_regression]
    return out | {"passed": not reasons, "reasons": reasons,
                  "borough_change": {b: round(float(c), 4) for b, c in judged["change"].items()},
                  "not_judged": {b: int(n) for b, n in by.loc[by["n"] < min_trips, "n"].items()}}
