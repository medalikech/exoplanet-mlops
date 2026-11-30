import json
import os
import tempfile

import joblib
import mlflow
import mlflow.sklearn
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


def log_model(model):
    # every model is an sklearn Pipeline, so one flavor is enough
    return mlflow.sklearn.log_model(
        model, name="model", skops_trusted_types=TRUSTED_TYPES
    )


def load_champion():
    """Return (model, model_version) of the current champion, or (None, None)."""
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except MlflowException:
        return None, None  # no champion registered yet
    with tempfile.TemporaryDirectory() as tmp:
        local = client.download_artifacts(mv.run_id, "joblib/model.joblib", tmp)
        return joblib.load(local), mv


# --- Train challengers ---
best = {"f1": -1}
for name, model in models.items():
    with mlflow.start_run(run_name=name):
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        proba = model.predict_proba(Xte)[:, 1]
        m = {
            "accuracy": accuracy_score(yte, pred),
            "f1": f1_score(yte, pred),
            "roc_auc": roc_auc_score(yte, proba),
        }
        mlflow.log_param("model", name)
        mlflow.log_param("cycle", cycle)
        mlflow.log_param("train_rows", len(train))
        mlflow.log_params(params)
        mlflow.log_metrics(m)
        info = log_model(model)
        if m["f1"] > best["f1"]:
            best = {
                "name": name,
                "f1": m["f1"],
                "model": model,
                "uri": info.model_uri,
                "metrics": m,
                "run_id": mlflow.active_run().info.run_id,
            }

# --- Champion / challenger on the SAME (newest) test set ---
champion_model, champ_mv = load_champion()
champ_f1 = None
if champion_model is not None:
    champ_f1 = float(f1_score(yte, champion_model.predict(Xte)))
    print(f"Current champion (v{champ_mv.version}) scores F1={champ_f1:.3f} on the NEW data")

margin = params.get("min_improvement", 0.0)
promote = champ_f1 is None or best["f1"] > champ_f1 + margin

mv = mlflow.register_model(best["uri"], MODEL_NAME)
client.set_model_version_tag(MODEL_NAME, mv.version, "f1", str(best["f1"]))
client.set_model_version_tag(MODEL_NAME, mv.version, "algorithm", best["name"])
client.set_model_version_tag(MODEL_NAME, mv.version, "cycle", str(cycle))

if promote:
    client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
    joblib.dump(best["model"], MODEL_PATH)
    client.log_artifact(best["run_id"], MODEL_PATH, artifact_path="joblib")
    print(
        f"PROMOTED v{mv.version} ({best['name']}, F1={best['f1']:.3f}); "
        f"previous champion F1={champ_f1}"
    )
else:
    joblib.dump(champion_model, MODEL_PATH)
    print(
        f"REJECTED challenger {best['name']} F1={best['f1']:.3f} <= "
        f"champion F1={champ_f1:.3f}; restored champion v{champ_mv.version}"
    )

with open("reports/metrics.json", "w") as f:
    json.dump(
        {
            "cycle": cycle,
            "best_model": best["name"],
            "promoted": bool(promote),
            "version": int(mv.version),
            "champion_f1_on_new_data": champ_f1,
            **best["metrics"],
        },
        f,
        indent=2,
    )