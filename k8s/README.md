# Running on Kubernetes (K3s in Docker)

Needs Docker Desktop, `kubectl` and k3d (`winget install k3d.k3d`). Run from the repo root, after `dvc repro`:

```powershell
python -m smarteta.registry add models/serving
docker build -t smarteta-api:v1 .
k3d cluster create --config k3d.yaml
k3d image import smarteta-api:v1 -c smarteta
kubectl config use-context k3d-smarteta
kubectl apply -f k8s/
```

If `ingress.yaml` fails with "no matches for kind Middleware", Traefik is still starting: wait 30 s and apply again.

- Demo page: http://127.0.0.1:8080, API: http://127.0.0.1:8080/docs (rate-limited to 100 requests/s per client)
- Prometheus and its alerts: http://127.0.0.1:9090/alerts

| File | Contents |
|---|---|
| `deployment.yaml` | 2 API replicas, readiness/liveness probes, zero-downtime rolling updates, non-root |
| `service.yaml` | load-balanced Service, plus a headless one so Prometheus sees every pod |
| `ingress.yaml` | public entry point with rate limiting |
| `redis.yaml` | live weather and traffic features shared by all replicas |
| `prometheus.yaml` | scraping plus 8 alerts (service, real error, drift, live data), each with a severity and what to do; nobody is notified yet |

## Replay Nov–Dec 2024 (simulated production)

```powershell
docker build -f Dockerfile.replay -t smarteta-replay:v1 .
k3d image import smarteta-replay:v1 -c smarteta
kubectl apply -f k8s/jobs/replay.yaml
```

Takes about 14 minutes at full speed. For a live demo, shorten it with the arguments shown in `k8s/jobs/replay.yaml`.
Watch `smarteta_live_mae_minutes` and `smarteta_drift_psi` in Prometheus (drift appears after 7 simulated days). Import images one at a time.

Add `--outage-start 2024-11-21T17:00 --outage-minutes 60` to stop the traffic feed for an hour and watch the fallback.

## Promote and roll back a model

Every model version gets its own image tag; reusing a tag would make a rollback bring back the same model.

```powershell
python -m smarteta.registry add models/challenger
python -m smarteta.registry promote 2
docker build -t smarteta-api:v2 .
k3d image import smarteta-api:v2 -c smarteta
kubectl set image deployment/smarteta-api api=smarteta-api:v2
```

Use the version number the registry prints as the image tag. Then write the same tag in `deployment.yaml`; otherwise
the next `kubectl apply -f k8s/` puts v1 back.

`promote` refuses a model that did not pass the gate in `reports/retrain.json`, or that was compared with a model that
is no longer the champion. The next retraining compares with the promoted model by itself; DVC does not track the
registry, so after a promotion run it with `dvc repro -f -s retrain`. To go back:

```powershell
python -m smarteta.registry rollback
kubectl rollout undo deployment/smarteta-api
```

Both versions use the same route medians, so the traffic data in Redis stays valid for either.
Predictions are logged as one JSON line each: `kubectl logs -l app=smarteta-api --tail=-1`. Pod logs rotate, so a real
deployment would ship them to storage.

## Failure tests

Both send requests from a pod inside the cluster and overwrite their file in `reports/`:

```powershell
python scripts\test_k8s_reliability.py pods
python scripts\test_k8s_reliability.py rollout --image smarteta-api:v2
```

The first deletes six pods under load, three normally and three by force. The second rolls out another version and goes back.

Remove everything with `k3d cluster delete smarteta`.
