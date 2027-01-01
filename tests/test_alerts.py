from pathlib import Path

import yaml

from smarteta.context import TRAFFIC
from smarteta.monitoring import NUMERIC

CONFIG = next(yaml.safe_load_all((Path(__file__).parent.parent / "k8s" / "prometheus.yaml").read_text(encoding="utf-8")))
RULES = [r for g in yaml.safe_load(CONFIG["data"]["alerts.yml"])["groups"] for r in g["rules"]]


def test_every_alert_says_how_bad_it_is_and_what_to_do():
    assert len(RULES) == 8
    for r in RULES:
        assert r["labels"]["severity"] in {"critical", "warning", "info"}, r["alert"]
        assert r["annotations"]["summary"] and r["annotations"]["action"], r["alert"]


def test_drift_alert_ignores_the_input_the_served_model_does_not_use():
    drift = next(r for r in RULES if r["alert"] == "InputDrift")["expr"]
    assert "temp_c" in NUMERIC and "temp_c" not in TRAFFIC      # still measured, for the chart
    assert 'column!="temp_c"' in drift
