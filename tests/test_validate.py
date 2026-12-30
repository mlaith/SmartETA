import pandas as pd

from smarteta.validate import apply_rules


def _raw(rows):
    return pd.DataFrame(rows, columns=["tpep_pickup_datetime", "tpep_dropoff_datetime",
                                       "PULocationID", "DOLocationID"])


def test_rules_drop_each_bad_case():
    t = pd.Timestamp
    raw = _raw([
        (t("2024-03-05 10:00"), t("2024-03-05 10:20"), 100, 200),   # good
        (t("2024-03-05 10:00"), t("2024-03-05 10:20"), 264, 200),   # unknown zone
        (t("2024-03-05 10:00"), t("2024-03-05 10:20"), 100, 265),   # outside NYC
        (t("2024-02-28 10:00"), t("2024-02-28 10:20"), 100, 200),   # wrong month
        (t("2024-03-05 10:00"), t("2024-03-05 10:00:30"), 100, 200),  # < 1 min
        (t("2024-03-05 10:00"), t("2024-03-05 14:00"), 100, 200),   # > 180 min
        (t("2024-03-05 10:00"), t("2024-03-05 09:50"), 100, 200),   # negative
        (None, t("2024-03-05 10:20"), 100, 200),                    # missing
        (t("2024-03-05 10:00"), t("2024-03-05 10:20"), 100, 200),   # refund: the good trip again
    ])
    clean, log = apply_rules(raw, 2024, 3)
    assert len(clean) == 1
    assert clean["duration_min"].iloc[0] == 20
    removed = {r["rule"]: r["removed"] for r in log}
    assert removed["unknown zone (264/265 or not 1-263)"] == 2
    assert removed["pickup outside the file's month"] == 1
    assert removed["repeated record of the same trip"] == 1
    assert log[-1]["remaining"] == 1
    assert sum(r["removed"] for r in log) == len(raw) - 1


def test_boundaries_are_inclusive():
    t = pd.Timestamp
    raw = _raw([(t("2024-03-31 23:59"), t("2024-04-01 00:00"), 1, 2),        # exactly 1 min
                (t("2024-03-01 00:00"), t("2024-03-01 03:00"), 1, 2)])       # exactly 180 min
    clean, _ = apply_rules(raw, 2024, 3)
    assert len(clean) == 2
