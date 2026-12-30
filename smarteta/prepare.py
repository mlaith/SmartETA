"""Stage 2 - validate, sample and split chronologically.

Output: data/processed/{train,val,test,replay}.parquet and reports/validation_report.{json,md}
Also data/trips/{month}.parquet: ALL valid trips, needed for traffic features (the sample is too sparse).
"""
import json

import pandas as pd

from smarteta.config import DATA, PROCESSED, REPORTS, load_params, raw_trip_file
from smarteta.validate import KEEP, apply_rules


def main() -> None:
    params = load_params()
    p, s = params["data"], params["split"]
    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (DATA / "trips").mkdir(parents=True, exist_ok=True)

    parts, report = [], {}
    for m in p["months"]:
        raw = pd.read_parquet(raw_trip_file(p["year"], m), columns=KEEP)
        clean, log = apply_rules(raw, p["year"], m, p["min_minutes"], p["max_minutes"])
        n = min(p["sample_per_month"], len(clean))
        sample = clean.sample(n=n, random_state=p["seed"] + m).sort_values("pickup_datetime")
        clean["sampled"] = clean.index.isin(sample.index)
        clean.to_parquet(DATA / "trips" / f"{m:02d}.parquet", index=False)
        log.append({"rule": f"fixed-seed sample (seed {p['seed']}+month)",
                    "removed": len(clean) - n, "remaining": n})
        report[f"{p['year']}-{m:02d}"] = log
        parts.append(sample)
        print(f"  {p['year']}-{m:02d}: raw {len(raw):,} -> clean {len(clean):,} -> sample {n:,}")

    df = pd.concat(parts, ignore_index=True)
    month = df["pickup_datetime"].dt.month
    split_rows = {}
    for name in ("train", "val", "test", "replay"):
        part = df[month.isin(s[f"{name}_months"])].reset_index(drop=True)
        part.to_parquet(PROCESSED / f"{name}.parquet", index=False)
        split_rows[name] = len(part)

    with open(REPORTS / "validation_report.json", "w", encoding="utf-8") as f:
        json.dump({"per_month": report, "split_rows": split_rows}, f, indent=2)
    write_markdown(report, split_rows)
    print("split rows:", split_rows)


def write_markdown(report: dict, split_rows: dict) -> None:
    rules = [r["rule"] for r in next(iter(report.values()))]
    lines = ["# Validation report", "",
             "Rows removed by each rule (applied in this order), per month.", "",
             "| month | " + " | ".join(rules) + " |",
             "|---" * (len(rules) + 1) + "|"]
    for month, log in report.items():
        cells = [f"{log[0]['remaining']:,}"] + [f"-{r['removed']:,}" for r in log[1:]]
        lines.append(f"| {month} | " + " | ".join(cells) + " |")
    tot_raw = sum(l[0]["remaining"] for l in report.values())
    tot_clean = sum(l[-2]["remaining"] for l in report.values())
    lines += ["", f"Total raw rows: {tot_raw:,}. After validation: {tot_clean:,} "
              f"({100 * tot_clean / tot_raw:.1f}%).", "",
              "Split (chronological): " + ", ".join(f"{k} {v:,}" for k, v in split_rows.items())]
    (REPORTS / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
