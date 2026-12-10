import numpy as np
import pandas as pd


def regression_metrics(y_true, y_pred) -> dict:
    err = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    return {"mae": float(err.mean()),
            "rmse": float(np.sqrt(((np.asarray(y_true) - np.asarray(y_pred)) ** 2).mean())),
            "p90_abs_err": float(np.quantile(err, 0.9))}


def mae_by_group(y_true, y_pred, groups) -> dict:
    err = pd.Series(np.abs(np.asarray(y_true) - np.asarray(y_pred)))
    return err.groupby(np.asarray(groups)).mean().round(3).to_dict()
