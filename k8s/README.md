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

Remove everything with `k3d cluster delete smarteta`.
