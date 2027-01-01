# SmartETA

Predicts how long an NYC yellow-taxi trip will take **at booking time**, from only
three inputs: pickup zone, dropoff zone and planned pickup time. Anything known only
after the trip (distance, fare, dropoff time) is never used as an input.

Who it is for, who it works worse for, and what it must not be used for: [MODEL_CARD.md](MODEL_CARD.md).

ITU YZV 448E MLOps course project. Everything runs end to end on a laptop.

![One real trip and what was known when it was booked](reports/graphical_abstract.png)

## Live demo

Needs Docker Desktop and the results of `dvc repro` (sections 1 and 2 below). Register the model once, then start everything:

```powershell
python -m smarteta.registry add models/serving
```
```powershell
docker compose up --build
```

- **Demo page: http://127.0.0.1:8000** Choose two zones on the map or in the lists. The page shows the time, the 80% range and
  which live data was used, and next to it the state of the running system: real error, latency, drift and alerts.
- Prometheus: http://127.0.0.1:9090/alerts

The replay plays 9 to 13 December 2024 in about 10 minutes. The error chart starts after a few simulated hours, and the error
passes its alert limit on the way. Drift needs 7 simulated days, so it stays empty in this short replay. To show what happens when live
data is lost, stop Redis for a moment; the page then says that the backup model answered and, after about 20 seconds, that the replay has stopped:

```powershell
docker compose pause redis
```
```powershell
docker compose unpause redis
```

Play it again with `docker compose restart replay`; stop everything with `docker compose down`. The same page is served on Kubernetes
at http://127.0.0.1:8080 (see `k8s/README.md`).

## Results

Trained on Jan–Jun 2024, chosen on Jul–Aug (validation), reported on Sep–Oct (test). Nov–Dec is held back
for the production replay. 200,000 validated trips sampled per month (seed 42); traffic features use all 40M.

| model | val MAE | test MAE | test RMSE | test p90 abs err |
|---|---|---|---|---|
| **LightGBM + traffic (served)** | **3.494** | **3.895** | 6.235 | 8.306 |
| LightGBM + weather + traffic | 3.496 | 3.897 | 6.245 | 8.303 |
| LightGBM (route and time only) | 3.714 | 4.113 | 6.657 | 9.037 |
| LightGBM + weather | 3.752 | 4.104 | 6.656 | 8.980 |
| Ridge | 4.041 | 4.467 | 7.220 | 9.597 |
| Zone-pair × hour median | 3.946 | 4.552 | 7.589 | 10.133 |
| Global median | 8.845 | 9.564 | 15.231 | 22.233 |

- **Weather does not help once traffic is known:** rain slows trips by only 2–4%, single trips vary by about 37%, and the
  traffic feature already shows the same slowdown. Even on the 8 rainiest Nov–Dec days, adding weather to the traffic
  model does not help (4.36 against 4.33). Without traffic it helps a little on those days: 4.87 → 4.79
  (`reports/weather_analysis.json`, `reports/robustness.json`).
- **Simulated production (Nov–Dec replay):** 91,500 live predictions, none failed. MAE 4.02 (test: 3.90), interval coverage
  79.2%. Error passed the alert limit (20% above test) on 3 of 61 days, worst on 12 December (5.27), when trips ran
  longer than predicted. Input drift alone is a poor alarm: temperature drifts every week without error following it,
  and the served model does not use it, so it is measured but no longer raises an alert (`reports/replay.json`).
- **Typical, not average:** the median error is close to zero (−0.05 min on test), but some trips run very late, so the average trip takes
  0.84 min longer than predicted (Bronx: 2.54). Relative to trip time the error is 23% in Manhattan and 31% in the Bronx (`reports/bias.json`).
- **Leakage:** a model with a realistic bug (recent trips chosen by pick-up time) claims 3.77 offline but gets 3.94
  with the data really available, worse than the correct model's 3.90 (`reports/leakage.json`).
- **80% interval:** covers 79.8% of test trips, average width 11.9 min; Manhattan 80%, Queens 79%, Brooklyn 81%,
  Bronx 82% (`reports/intervals.json`).
- **Live traffic lost:** the API switches to the plain model (4.11) instead of using the traffic model blind (4.57).
  A feed that is only late costs little: 3.92 at 15 minutes behind, 3.96 at 25 (`reports/robustness.json`).
- **Retraining:** a model retrained on Jan–Sep beat the current one on November (3.758 against 3.769), and none of the
  four boroughs with at least 500 trips got worse, so it passed the promotion gate. Newark (3 trips) and Staten Island (7)
  are too small to judge. Its backup model for lost traffic passed the same gate (3.968 against 4.024). In December, which had no say in the decision, it was also slightly better:
  4.223 against 4.248. December is hard for both, so retraining alone does not fix it (`reports/retrain.json`).
- **Promotion and rollback:** about 13 s and 9 s on Kubernetes; none of 2,427 requests sent meanwhile failed
  (`reports/rollout.json`). In a one-hour traffic outage the API kept answering with the plain model, and the
  stale-traffic alert fired. The error in those seven hours was 5.45, but the same trips score 5.37 without the outage: the day was hard anyway
  (`reports/replay_outage.json`, `reports/bias.json`).
- **Pod loss:** with 2 replicas under load, none of 4,622 requests failed while a pod was deleted six times (three normal,
  three forced). A replacement was ready in about 10 s (`reports/pod_recovery.json`).
- **Serving** (16 clients, 1 CPU per pod): 1 / 2 / 4 replicas handle about 210 / 325 / 400 requests/s
  (`reports/scaling.json`). One client: p50 5 ms, p95 7 ms.

Errors by borough, airport, time of day and rain: `reports/results_by_slice.csv`. Validation counts: `reports/validation_report.md`.

## Project layout

```
params.yaml            every tunable setting (months, sample size, seed, model params)
dvc.yaml / dvc.lock    the pipeline: which stage produces which file
smarteta/              the Python package
  ingest.py            download raw TLC files
  weather.py           download and clean hourly NOAA airport weather
  validate.py          data-quality rules
  prepare.py           validate + sample + chronological split
  features.py          booking-time features, training-period route medians
  context.py           weather + recent-traffic features, joined without using the future
  online.py            the same live features in Redis, for serving
  models.py            baselines, Ridge and LightGBM (with 80% intervals)
  train.py, evaluate.py  training and evaluation, logged to MLflow
  interval.py          calibrated 80% interval for the best model -> models/serving
  replay.py            replays Nov–Dec through the live system; labelled error and drift (monitoring.py)
  retrain.py           trains on newer months and applies the promotion gate
  registry.py          model versions: add, promote, rollback
  robustness.py        experiments: late traffic feed, rainy days
  leakage.py           experiment: how misleading a leaky traffic feature is
  api/main.py          FastAPI service
  api/static/          demo page and zone outlines
docker-compose.yml     the live demo without Kubernetes
MODEL_CARD.md          intended use, results per borough, limits, privacy
scripts/               load benchmark, Kubernetes failure tests, weather and bias analysis, figures and map
tests/                 pytest tests (run in GitHub Actions on every push)
k8s/, k3d.yaml         Kubernetes manifests and local K3s cluster (see k8s/README.md)
reports/               results, validation report, graphical abstract
```

## Running it on Windows (PowerShell)

All commands are run from the project folder.

### 1. Python environment (once)

A virtual environment (`.venv`) is a private copy of Python just for this project,
so its packages don't clash with anything else on your machine. We use Python 3.12
because some libraries don't support 3.14 yet.

```powershell
py -3.12 -m venv .venv
```
```powershell
.\.venv\Scripts\Activate.ps1
```
```powershell
python -m pip install -r requirements.txt
```

If `Activate.ps1` is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
Activate the environment again in every new terminal.

### 2. Run the whole pipeline with DVC

DVC (Data Version Control) runs the stages in `dvc.yaml` in order and remembers what
each one produced. Running it again only re-runs stages whose code, data or
parameters changed.

```powershell
dvc repro
```

Stages: `ingest` (downloads ~690 MB, skipped if present) → `weather` → `prepare` (validation,
sampling, split) → `features` → `context` (weather and traffic from all 40M trips) → `train` →
`evaluate` → `interval`, `leakage`, `replay_data`, `retrain` and `robustness`.

Useful DVC commands:

```powershell
dvc dag
```
```powershell
dvc metrics show
```
```powershell
dvc push
```

`dvc push` copies the data and models into the local DVC remote
`..\smarteta-dvc-remote` (a folder next to this repo). Git stores only small
pointer files (`dvc.lock`); `dvc pull` restores the data from the remote.

Try changing `sample_per_month` in `params.yaml` and running `dvc repro` again:
DVC re-runs everything from `prepare` onward.

### 3. Look at the experiments in MLflow

Every training run is logged (parameters, metrics, model file) in `mlflow.db`,
with files under `mlruns/`.

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open http://127.0.0.1:5000 and the `smarteta-stage1` experiment.

### 4. Run the tests

```powershell
pytest -q
```

The same tests run on GitHub Actions on every push, which also builds the API image and asks it for a prediction
(`.github/workflows/ci.yml`).

### 5. Run the API

```powershell
uvicorn smarteta.api.main:app --port 8000
```

Then open http://127.0.0.1:8000 for the demo page, http://127.0.0.1:8000/docs for the API, or in a second terminal:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body '{"pickup_zone":161,"dropoff_zone":132,"pickup_datetime":"2024-10-15T17:30:00"}'
```

Zone IDs are TLC LocationIDs (`data/raw/taxi_zone_lookup.csv`; 161 = Midtown Center, 132 = JFK Airport).

Latency benchmark (with the API running):

```powershell
python scripts\benchmark_latency.py -n 1000
```

### 6. Run only the API in Docker

Without Redis there is no live traffic, so the backup model answers; use the live demo above for the full system.

Start Docker Desktop first. The image contains only the serving code and the model that is
`champion` in the registry, so register the model first (once).

```powershell
python -m smarteta.registry add models/serving
```
```powershell
docker build -t smarteta-api:v1 .
```
```powershell
docker run --rm -p 8000:8000 smarteta-api:v1
```

### 7. Rebuild the figure and the extra analyses

Run after `dvc repro`. The first draws the graphical abstract, the second measures the effect of weather with its 95% ranges,
the third measures whether predictions are too short or too long per borough.

```powershell
python scripts\make_graphical_abstract.py
```
```powershell
python scripts\analyze_weather.py
```
```powershell
python scripts\analyze_bias.py
```

The pod-deletion and rollout tests need the cluster: see `k8s/README.md`.

## Validation rules

Applied per month, in order (counts in `reports/validation_report.md`):
1. drop rows with a missing pickup/dropoff time or zone;
2. drop unknown zones (264 "Unknown", 265 "Outside of NYC");
3. drop pickups outside the file's month;
4. drop durations outside 1–180 minutes;
5. drop repeated records of the same trip (mostly refunds, which TLC records as a second row).

## Status

Done: weather and traffic features (offline and in Redis), feature and leakage experiments, calibrated intervals,
K3s deployment with Prometheus metrics and alerts, scaling test, Nov–Dec replay with live error and drift,
retraining with a promotion gate, model registry, rollback, prediction log, demo page.
