# SmartETA

Predicts how long an NYC yellow-taxi trip will take **at booking time**, from only
three inputs: pickup zone, dropoff zone and planned pickup time. Anything known only
after the trip (distance, fare, dropoff time) is never used as an input.

ITU YZV 448E MLOps course project. Stage 1 (this README) runs end to end on a laptop.

## Results so far (Stage 1)

Trained on Jan–Jun 2024, chosen on Jul–Aug (validation), reported on Sep–Oct (test).
200,000 validated trips sampled per month (seed 42). Numbers are minutes.

| model | val MAE | val RMSE | val p90 abs err | test MAE | test RMSE | test p90 abs err |
|---|---|---|---|---|---|---|
| LightGBM | 3.816 | 6.064 | 8.113 | **4.217** | 6.863 | 9.281 |
| Ridge | 4.438 | 7.007 | 9.134 | 4.819 | 7.838 | 10.288 |
| Zone-pair × hour median | 4.486 | 8.076 | 9.325 | 5.078 | 8.949 | 11.200 |
| Global median | 8.869 | 13.959 | 20.117 | 9.581 | 15.297 | 22.367 |

Per-borough errors: `reports/results_by_borough.csv`. Validation counts: `reports/validation_report.md`.
API latency (1,000 sequential requests, this laptop): local p50 58 ms / p95 69 ms; in Docker p50 55 ms / p95 77 ms.

## Project layout

```
params.yaml            every tunable setting (months, sample size, seed, model params)
dvc.yaml / dvc.lock    the pipeline: which stage produces which file
smarteta/              the Python package
  ingest.py            download raw TLC files
  weather.py           download and clean hourly NOAA airport weather
  validate.py          data-quality rules
  prepare.py           validate + sample + chronological split
  features.py          booking-time features, train-only zone statistics
  models.py            the 4 models (all take raw requests, return minutes)
  train.py, evaluate.py  training and evaluation, logged to MLflow
  api/main.py          FastAPI service
scripts/               latency and load benchmark, graphical abstract
tests/                 pytest tests (run in GitHub Actions on every push)
k8s/, k3d.yaml         Kubernetes manifests and local K3s cluster (see k8s/README.md)
reports/               results, validation report, progress report (LaTeX)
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
sampling, split, ~35 s) → `features` → `train` (~1.5 min) → `evaluate`.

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

The same tests run on GitHub Actions on every push (`.github/workflows/ci.yml`).

### 5. Run the API

```powershell
uvicorn smarteta.api.main:app --port 8000
```

Then open http://127.0.0.1:8000/docs for an interactive page, or in a second terminal:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body '{"pickup_zone":161,"dropoff_zone":132,"pickup_datetime":"2024-10-15T17:30:00"}'
```

Zone IDs are TLC LocationIDs (`data/raw/taxi_zone_lookup.csv`; 161 = Midtown Center, 132 = JFK Airport).

Latency benchmark (with the API running):

```powershell
python scripts\benchmark_latency.py -n 1000
```

### 6. Run the API in Docker

Start Docker Desktop first. The image contains only the serving code and the best model.

```powershell
docker build -t smarteta-api:0.2 .
```
```powershell
docker run --rm -p 8000:8000 smarteta-api:0.2
```

### 7. Rebuild the graphical abstract

```powershell
python scripts\make_graphical_abstract.py
```

## Validation rules

Applied per month, in order (counts in `reports/validation_report.md`):
1. drop rows with a missing pickup/dropoff time or zone;
2. drop unknown zones (264 "Unknown", 265 "Outside of NYC");
3. drop pickups outside the file's month;
4. drop durations outside 1–180 minutes.

## Stage 2 status

Done: Nov–Dec replay split, weather ingestion, K3s deployment with Prometheus metrics and alerts.
Not done yet: weather and traffic features in the model, Redis, event replay, labelled error and
drift monitoring, retraining and promotion.
