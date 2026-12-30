# Running on Kubernetes (K3s in Docker)

Needs Docker Desktop, `kubectl` and k3d (`winget install k3d.k3d`). Run from the repo root, after `dvc repro`:

```powershell
docker build -t smarteta-api:0.3 .
k3d cluster create --config k3d.yaml
k3d image import smarteta-api:0.3 -c smarteta
kubectl config use-context k3d-smarteta
kubectl apply -f k8s/
```

If `ingress.yaml` fails with "no matches for kind Middleware", Traefik is still starting: wait 30 s and apply again.

- API: http://127.0.0.1:8080/docs (rate-limited to 100 requests/s per client)
- Prometheus and its alerts: http://127.0.0.1:9090/alerts

| File | Contents |
|---|---|
| `deployment.yaml` | 2 API replicas, readiness/liveness probes, zero-downtime rolling updates, non-root |
| `service.yaml` | load-balanced Service, plus a headless one so Prometheus sees every pod |
| `ingress.yaml` | public entry point with rate limiting |
| `redis.yaml` | live weather and traffic features shared by all replicas |
| `prometheus.yaml` | scraping plus alerts for API down, p95 above 100 ms and errors above 1% |

## Replay Nov–Dec 2024 (simulated production)

```powershell
docker build -f Dockerfile.replay -t smarteta-replay:0.3 .
k3d image import smarteta-replay:0.3 -c smarteta
kubectl apply -f k8s/jobs/replay.yaml
```

Takes about 14 minutes at full speed. For a live demo, shorten it with the arguments shown in `k8s/jobs/replay.yaml`.
Watch `smarteta_live_mae_minutes` and `smarteta_drift_psi` in Prometheus (drift appears after 7 simulated days). Import images one at a time.

Remove everything with `k3d cluster delete smarteta`.
