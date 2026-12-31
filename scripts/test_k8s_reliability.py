"""Delete pods, or change the model, while requests are running, and count failures.

  python scripts/test_k8s_reliability.py pods                              -> reports/pod_recovery.json
  python scripts/test_k8s_reliability.py rollout --image smarteta-api:v2   -> reports/rollout.json

Needs the cluster of k8s/README.md. The load comes from a pod inside it, so the public rate limit and Windows networking
play no part. Only the chosen kubectl context is touched.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
LOAD_POD = "smarteta-load"


def kubectl(*args: str) -> str:
    return subprocess.run(["kubectl", "--context", CONTEXT, *args], check=True, capture_output=True, text=True).stdout


def deployment() -> dict:
    return json.loads(kubectl("get", "deployment", "smarteta-api", "-o", "json"))


def ready_pods() -> set[str]:
    pods = json.loads(kubectl("get", "pods", "-l", "app=smarteta-api", "-o", "json"))["items"]
    return {p["metadata"]["name"] for p in pods if "deletionTimestamp" not in p["metadata"]
            and any(c["type"] == "Ready" and c["status"] == "True" for c in p["status"].get("conditions", []))}


class Load:
    """Four clients asking for predictions until the block ends."""

    def __init__(self, image: str, seconds: int):
        self.image, self.seconds = image, seconds

    def __enter__(self):
        kubectl("delete", "pod", LOAD_POD, "--ignore-not-found")
        self.job = subprocess.Popen(
            ["kubectl", "--context", CONTEXT, "run", LOAD_POD, f"--image={self.image}", "--image-pull-policy=IfNotPresent", "--restart=Never",
             "--rm", "-i", "--quiet", "--command", "--", "python", "-", "--url", "http://smarteta-api", "--clients", "4", "--seconds", str(self.seconds)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.job.stdin.write((ROOT / "scripts" / "benchmark_latency.py").read_text(encoding="utf-8"))
        self.job.stdin.close()
        self.job.stdin = None
        began = time.monotonic()                 # `kubectl wait` would fail while the pod does not exist yet
        while kubectl("get", "pod", LOAD_POD, "--ignore-not-found", "-o", "jsonpath={.status.phase}") != "Running":
            if time.monotonic() - began > 60 or self.job.poll() is not None:
                self.stop()
                raise SystemExit("the load pod did not start")
            time.sleep(.2)
        time.sleep(3)
        self.end = time.monotonic() + self.seconds - 6       # everything measured must fall inside the load
        return self

    def stop(self):
        self.job.kill()
        kubectl("delete", "pod", LOAD_POD, "--ignore-not-found", "--grace-period=1")

    def __exit__(self, *exc):
        if exc[0]:
            self.stop()
            return
        if time.monotonic() > self.end:
            self.stop()
            raise SystemExit("the load ended before the test did; use a larger --seconds")
        out = self.job.communicate()[0]
        r = json.loads(next(line for line in out.splitlines() if line.startswith("{")))
        self.result = {"requests": r["n"], "failed": r["failed"], "answers": r["status"], "p95_ms": r["p95_ms"], "max_ms": r["max_ms"]}


def delete_pods(force: bool, times: int, seconds: int, image: str) -> dict:
    wanted, took = deployment()["spec"]["replicas"], []
    with Load(image, seconds) as load:
        for _ in range(times):
            victim = sorted(ready_pods())[0]
            began = time.monotonic()
            kubectl("delete", "pod", victim, "--wait=false", *(["--grace-period=0", "--force"] if force else []))
            while len(ready_pods() - {victim}) < wanted:
                if time.monotonic() - began > 120:
                    raise SystemExit("no replacement was ready after two minutes")
                time.sleep(.2)
            took.append(round(time.monotonic() - began, 1))
            time.sleep(2)
    return {"deletions": times, **load.result, f"seconds_until_{wanted}_ready_pods": took}


def rollout(image: str, seconds: int, load_image: str) -> dict:
    def timed(*command: str) -> float:
        began = time.monotonic()
        kubectl(*command)
        kubectl("rollout", "status", "deployment/smarteta-api", "--timeout=120s")
        return round(time.monotonic() - began, 1)

    with Load(load_image, seconds) as load:
        promote = timed("set", "image", "deployment/smarteta-api", f"api={image}")
        time.sleep(2)
        back = timed("rollout", "undo", "deployment/smarteta-api")
    return {"load": f"4 clients during {load_image} -> {image} and back", **load.result,
            "promote_seconds": promote, "rollback_seconds": back}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("test", choices=["pods", "rollout"])
    ap.add_argument("--image", help="image to roll out, already imported into the cluster")
    ap.add_argument("--context", default="k3d-smarteta")
    ap.add_argument("--seconds", type=int, default=60, help="length of each load run")
    ap.add_argument("--times", type=int, default=3, help="pods to delete, per kind of deletion")
    a = ap.parse_args()
    CONTEXT = a.context
    current = deployment()["spec"]["template"]["spec"]["containers"][0]["image"]
    if a.test == "pods":
        name, out = "pod_recovery.json", {"load": "4 clients, one pod deleted at a time",
                                          **{k: delete_pods(k == "forced", a.times, a.seconds, current) for k in ("normal", "forced")}}
    else:
        if not a.image or a.image == current:
            ap.error(f"--image must name a version other than the running one ({current})")
        name, out = "rollout.json", rollout(a.image, a.seconds, current)
    (ROOT / "reports" / name).write_text(json.dumps(out, indent=2) + "\n", newline="\n")
    print(json.dumps(out, indent=1))
