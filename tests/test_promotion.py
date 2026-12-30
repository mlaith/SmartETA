"""A worse model must never reach production, and the previous one must be one command away."""
import json

import mlflow
import numpy as np
import pytest

from smarteta import registry
from smarteta.metrics import gate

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
