"""Model versions in the MLflow registry, with two aliases: `champion` (to be served) and `previous` (for rollback).

  python -m smarteta.registry add models/serving      register a model; the first one becomes champion
  python -m smarteta.registry add models/challenger
  python -m smarteta.registry promote 2               refused unless version 2 passed the gate against the current champion
  python -m smarteta.registry rollback                swap champion and previous
  python -m smarteta.registry list

After each change models/deploy holds the champion; the Docker image is built from it.
"""
import argparse
import json
import shutil
from pathlib import Path

import mlflow

from smarteta import tracking
from smarteta.config import MODELS

NAME = "smarteta"
DEPLOY = MODELS / "deploy"


def _alias(client, alias: str) -> str | None:
    # No try/except: a failed read must stop the command. Read as "no champion yet", it would let a model skip the gate.
    found = client.search_registered_models(f"name='{NAME}'")
    version = found[0].aliases.get(alias) if found else None
    return None if version is None else str(version)


def _set_champion(client, version: str) -> None:
    # Files first: if the download fails, the aliases still describe what is in models/deploy.
    source = Path(mlflow.artifacts.download_artifacts(run_id=client.get_model_version(NAME, version).run_id, artifact_path="model"))
    DEPLOY.mkdir(parents=True, exist_ok=True)
    for f in source.iterdir():
        shutil.copy(f, DEPLOY / f.name)
    current = _alias(client, "champion")
    if current and current != str(version):
        client.set_registered_model_alias(NAME, "previous", current)
    client.set_registered_model_alias(NAME, "champion", version)
    print(f"champion: v{version} (previous: v{_alias(client, 'previous')}) -> {DEPLOY}")


def add(folder: Path) -> str:
    client, meta = mlflow.MlflowClient(), json.loads((folder / "model.json").read_text())
    if not client.search_registered_models(f"name='{NAME}'"):
        client.create_registered_model(NAME)
    with mlflow.start_run(run_name=f"register-{folder.name}") as run:
        mlflow.log_artifacts(str(folder), "model")
    tags = {k: str(meta[k]) for k in ("model", "version", "gate_passed", "compared_with") if k in meta}
    v = client.create_model_version(NAME, f"runs:/{run.info.run_id}/model", run.info.run_id, tags=tags).version
    print(f"registered {folder} as v{v}")
    if _alias(client, "champion") is None:
        _set_champion(client, v)
    return v


def promote(version: str) -> None:
    client = mlflow.MlflowClient()
    tags = client.get_model_version(NAME, version).tags
    if tags.get("gate_passed") != "True":
        raise SystemExit(f"v{version} did not pass the promotion gate (reports/retrain.json); not promoted")
    champion = client.get_model_version_by_alias(NAME, "champion").tags.get("version")
    if tags.get("compared_with") != champion:
        raise SystemExit(f"v{version} was compared with model {tags.get('compared_with')}, but the champion is {champion}; not promoted")
    _set_champion(client, version)


def rollback() -> None:
    client = mlflow.MlflowClient()
    previous = _alias(client, "previous")
    if previous is None:
        raise SystemExit("there is no previous version to roll back to")
    _set_champion(client, previous)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("add").add_argument("folder", type=Path)
    sub.add_parser("promote").add_argument("version")
    sub.add_parser("rollback")
    sub.add_parser("list")
    a = ap.parse_args()
    tracking.setup()
    if a.cmd == "add":
        add(a.folder)
    elif a.cmd == "promote":
        promote(a.version)
    elif a.cmd == "rollback":
        rollback()
    else:
        client = mlflow.MlflowClient()
        names = {_alias(client, x): x for x in ("previous", "champion")}
        for v in sorted(client.search_model_versions(f"name='{NAME}'"), key=lambda v: int(v.version)):
            print(f"v{v.version}  {names.get(str(v.version), ''):9} {v.tags}")


if __name__ == "__main__":
    main()
