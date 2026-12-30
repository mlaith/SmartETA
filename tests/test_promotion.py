"""A worse model must never reach production, and the previous one must be one command away."""
import json

import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException

from smarteta import registry, retrain
from smarteta.context import TRAFFIC, WEATHER
from smarteta.features import fit_pair_stats
from smarteta.metrics import gate
from smarteta.models import LightGBMETA

Y = np.full(2000, 20.0)
BOROUGH = np.repeat(["Manhattan", "Brooklyn"], [1400, 600])


def test_gate():
    old, tiny = Y + 4, np.array(["EWR"] * 10 + ["Manhattan"] * 1990)
    assert gate(Y, old, Y + 3, BOROUGH, .05, 500)["passed"]
    assert gate(Y, old, old, BOROUGH, .05, 500)["reasons"] == ["overall MAE is not lower"]
    unfair = np.where(BOROUGH == "Brooklyn", Y + 4.5, Y + 3)        # better overall, 12.5% worse in Brooklyn
    assert gate(Y, old, unfair, BOROUGH, .05, 500)["reasons"] == ["Brooklyn is 12.5% worse"]
    small = gate(Y, old, np.where(tiny == "EWR", Y + 9, Y + 3), tiny, .05, 500)
    assert small["passed"] and small["not_judged"] == {"EWR": 10}


def test_registry_promotes_only_after_the_gate_and_rolls_back(tmp_path, monkeypatch):
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    mlflow.set_experiment(experiment_id=mlflow.create_experiment("t", (tmp_path / "runs").as_uri()))
    monkeypatch.setattr(registry, "DEPLOY", tmp_path / "deploy")

    def add(name, **meta):
        (tmp_path / name).mkdir()
        (tmp_path / name / "model.json").write_text(json.dumps({"model": name, "version": name, **meta}))
        return registry.add(tmp_path / name)
    def deployed(): return json.loads((tmp_path / "deploy" / "model.json").read_text())["model"]
    add("first")
    bad, good = add("bad", gate_passed=False, compared_with="first"), add("good", gate_passed=True, compared_with="first")
    stale = add("stale", gate_passed=True, compared_with="first")      # judged against a model that is champion no more
    assert deployed() == "first"
    with pytest.raises(SystemExit):
        registry.promote(bad)
    assert deployed() == "first"
    registry.promote(good)
    assert deployed() == "good"
    with pytest.raises(SystemExit):
        registry.promote(stale)
    assert deployed() == "good"
    registry.rollback()
    assert deployed() == "first"

    # A database error while looking up the champion must not read as "no champion yet", which would skip the gate.
    search, calls = mlflow.MlflowClient.search_registered_models, []
    def locked(*args, **kwargs): raise MlflowException("database is locked")
    def locked_later(*args, **kwargs):          # `add` first checks that the model exists; the champion lookup comes after
        calls.append(1)
        return search(*args, **kwargs) if len(calls) == 1 else locked()
    with monkeypatch.context() as m:
        m.setattr(mlflow.MlflowClient, "search_registered_models", locked_later)
        m.setattr(mlflow.MlflowClient, "get_model_version_by_alias", locked)
        with pytest.raises(MlflowException):
            add("sneaky", gate_passed=False, compared_with="first")
    assert deployed() == "first"


def test_retraining_is_judged_against_the_current_champion(tmp_path, monkeypatch, zones, train_df):
    params = {"n_estimators": 5, "num_leaves": 4, "min_child_samples": 5}
    data = pd.concat([train_df.assign(pickup_datetime=train_df["pickup_datetime"] + pd.DateOffset(months=m)) for m in range(4)])
    data = data[data["pickup_datetime"].dt.month <= 4].assign(**dict.fromkeys(WEATHER + TRAFFIC, 0.0))
    for name, part in zip(("train", "val", "test", "replay"), np.array_split(np.arange(len(data)), 4)):
        data.iloc[part].to_parquet(tmp_path / f"{name}.parquet")

    def save(folder, version):
        model = LightGBMETA(zones, fit_pair_stats(train_df), params, extra=TRAFFIC).fit(data).fit_interval(data, data)
        model.fallback = LightGBMETA(zones, model.stats, params, "plain").fit(data).fit_interval(data, data)
        model.version = version
        folder.mkdir()
        joblib.dump(model, folder / "model.joblib")

    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    mlflow.set_experiment(experiment_id=mlflow.create_experiment("t", (tmp_path / "runs").as_uri()))
    monkeypatch.setattr(retrain.tracking, "setup", lambda: None)
    monkeypatch.setattr(retrain, "load_params", lambda: {"train": {"lgbm": params}, "retrain": {
        "train_months": [1], "calibrate_months": [2], "gate_months": [3], "report_months": [4],
        "max_borough_regression": .05, "min_borough_trips": 500}})
    for attr, folder in {"CONTEXT": "", "REPORTS": "", "SERVING": "serving", "DEPLOY": "deploy", "CHALLENGER": "challenger"}.items():
        monkeypatch.setattr(retrain, attr, tmp_path / folder)

    def compared_with():
        retrain.main()
        return json.loads((tmp_path / "challenger" / "model.json").read_text())["compared_with"]
    save(tmp_path / "serving", "first")
    assert compared_with() == "first"           # nothing registered yet
    save(tmp_path / "deploy", "promoted")
    assert compared_with() == "promoted"
