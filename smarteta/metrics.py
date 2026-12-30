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
