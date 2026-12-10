"""MLflow setup: run metadata in a local SQLite file, model files under ./mlruns.

View the runs with:  mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import mlflow

from smarteta.config import MLRUNS, ROOT

EXPERIMENT = "smarteta-stage1"
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"


def setup() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=MLRUNS.resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT)
