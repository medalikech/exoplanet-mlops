import json
import os

import mlflow
import optuna
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, cross_val_score

from modeling import build_model

with open("params.yaml") as f:
    cfg = yaml.safe_load(f)

train = pd.read_csv("data/train.csv")
X, y = train.drop(columns="target"), train["target"]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.set_experiment("exoplanet-tuning")


def objective(trial):
    p = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
    }
    with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
        score = cross_val_score(build_model("xgboost", p), X, y, cv=cv, scoring="f1").mean()
        mlflow.log_params(p)
        mlflow.log_metric("cv_f1", score)
    return score


with mlflow.start_run(run_name="optuna-xgboost"):
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=cfg["tune"]["n_trials"])
    mlflow.log_metric("best_cv_f1", study.best_value)
    mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
    with open("reports/best_params.json", "w") as f:
        json.dump(study.best_params, f, indent=2)

print(f"Best CV F1: {study.best_value:.3f}")
print(json.dumps(study.best_params, indent=2))