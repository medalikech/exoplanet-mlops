import json
import os
import tempfile
from datetime import UTC, datetime

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from modeling import build_model

MODEL_NAME = "tip-classifier"
MODEL_PATH = "models/model.joblib"
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
TRUSTED_TYPES = [
    "sklearn.tree._tree.Tree",
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBClassifier",
    "numpy.dtype",
]

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

with open("params.yaml") as f:
    cfg = yaml.safe_load(f)
params = cfg["train"]
METRIC = params.get("metric", "roc_auc")   # metric used to rank models and promote
cycle = cfg.get("data", {}).get("cycle")

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
Xtr, ytr = train.drop(columns="target"), train["target"]
Xte, yte = test.drop(columns="target"), test["target"]

models = {
    "logreg": build_model("logreg", {}),
    "random_forest": build_model(
        "random_forest",
        {"n_estimators": params["n_estimators"], "max_depth": params["max_depth"]},
    ),
    "xgboost": build_model("xgboost", cfg["xgboost"]),
}

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("tip-classifier")
client = MlflowClient()
if cycle == 1:
    # a new project history starts at cycle 1: drop any stale registry entries
    try:
        client.delete_registered_model(MODEL_NAME)
        print("Cycle 1: cleared previous registry history")
    except MlflowException:
        pass

def log_model(model):
    return mlflow.sklearn.log_model(
        model, name="model", skops_trusted_types=TRUSTED_TYPES
    )

def win_rate(y, p_new, p_old, n=200, seed=0):
    """Share of bootstrap resamples of the test set where the new model has the higher AUC."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    idx = np.arange(len(y))
    wins = valid = 0
    for _ in range(n):
        s = rng.choice(idx, len(idx))
        if y[s].min() == y[s].max():
            continue
        valid += 1
        wins += roc_auc_score(y[s], p_new[s]) > roc_auc_score(y[s], p_old[s])
    return wins / max(valid, 1)
def score_all(model):
    pred = model.predict(Xte)
    proba = model.predict_proba(Xte)[:, 1]
    return {
        "accuracy": accuracy_score(yte, pred),
        "f1": f1_score(yte, pred),
        "roc_auc": roc_auc_score(yte, proba),
    }


def load_champion():
    """Return (model, model_version) of the current champion, or (None, None)."""
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except MlflowException:
        return None, None
    with tempfile.TemporaryDirectory() as tmp:
        local = client.download_artifacts(mv.run_id, "joblib/model.joblib", tmp)
        return joblib.load(local), mv


# --- Train challengers ---
baseline = max(yte.mean(), 1 - yte.mean())
print(f"Trivial baseline accuracy: {baseline:.3f}")

best = {"score": -1}
for name, model in models.items():
    with mlflow.start_run(run_name=name):
        model.fit(Xtr, ytr)
        m = score_all(model)
        mlflow.log_param("model", name)
        mlflow.log_param("cycle", cycle)
        mlflow.log_param("train_rows", len(train))
        mlflow.log_param("selection_metric", METRIC)
        mlflow.log_params({k: v for k, v in params.items() if k != "metric"})
        mlflow.log_metrics(m)
        info = log_model(model)
        print(f"{name}: " + ", ".join(f"{k}={v:.3f}" for k, v in m.items()))
        if m[METRIC] > best["score"]:
            best = {
                "name": name,
                "score": m[METRIC],
                "model": model,
                "uri": info.model_uri,
                "metrics": m,
                "run_id": mlflow.active_run().info.run_id,
            }

# --- Champion / challenger on the SAME (newest) test set ---
champion_model, champ_mv = load_champion()
champ_metrics = score_all(champion_model) if champion_model is not None else None
champ_score = champ_metrics[METRIC] if champ_metrics else None
if champ_metrics:
    print(
        f"Current champion (v{champ_mv.version}) on the NEW data: "
        + ", ".join(f"{k}={v:.3f}" for k, v in champ_metrics.items())
    )
champion_drop = None
if champ_metrics:
    champion_drop = float(champ_mv.tags[METRIC]) - champ_score
    print(f"Champion {METRIC} change since its promotion: {-champion_drop:+.3f}")
    if champion_drop > params.get("auc_drop_alert", 0.015):
        print("ALERT: the live model degraded on new data")
margin = params.get("min_improvement", 0.0)
win = None
if champion_model is None:
    promote = True
else:
    win = win_rate(yte, best["model"].predict_proba(Xte)[:, 1],
                   champion_model.predict_proba(Xte)[:, 1])
    promote = best["score"] > champ_score + margin and win >= params.get("min_win_rate", 0.95)
    print(f"Challenger beats champion in {win:.0%} of bootstrap resamples")

mv = mlflow.register_model(best["uri"], MODEL_NAME)
client.set_model_version_tag(MODEL_NAME, mv.version, METRIC, str(best["score"]))
client.set_model_version_tag(MODEL_NAME, mv.version, "algorithm", best["name"])
client.set_model_version_tag(MODEL_NAME, mv.version, "cycle", str(cycle))

if promote:
    client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
    joblib.dump(best["model"], MODEL_PATH)
    client.log_artifact(best["run_id"], MODEL_PATH, artifact_path="joblib")
    print(
        f"PROMOTED v{mv.version} ({best['name']}, {METRIC}={best['score']:.3f}); "
        f"previous champion {METRIC}={champ_score}"
    )
else:
    joblib.dump(champion_model, MODEL_PATH)
    print(
        f"REJECTED challenger {best['name']} {METRIC}={best['score']:.3f} <= "
        f"champion {METRIC}={champ_score:.3f}; restored champion v{champ_mv.version}"
    )

with open("reports/metrics.json", "w") as f:
    json.dump(
        {
            "cycle": cycle,
            "selection_metric": METRIC,
            "best_model": best["name"],
            "promoted": bool(promote),
            "version": int(mv.version),
            "win_rate": win,
            "champion_drop": champion_drop,
            "trivial_baseline_accuracy": float(baseline),
            "champion_metrics_on_new_data": champ_metrics,
            **best["metrics"],
        },
        f,
        indent=2,
    )
if promote:
    served = {"version": int(mv.version), "algorithm": best["name"], "metric_value": best["score"]}
else:
    served = {"version": int(champ_mv.version), "algorithm": champ_mv.tags.get("algorithm"),
              "metric_value": float(champ_mv.tags[METRIC])}
with open("models/model_info.json", "w") as f:
    json.dump({**served, "metric_name": METRIC, "checked_in_cycle": cycle,
               "updated_at": datetime.now(UTC).isoformat()}, f, indent=2)