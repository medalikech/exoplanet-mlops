import json
import shutil
import tempfile

import joblib
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import pandas as pd
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

MODEL_NAME = "exoplanet-classifier"
MODEL_PATH = "models/model.joblib"
TRACKING_URI = "sqlite:///mlflow.db"

with open("params.yaml") as f:
    params = yaml.safe_load(f)["train"]

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
Xtr, ytr = train.drop(columns="target"), train["target"]
Xte, yte = test.drop(columns="target"), test["target"]

models = {
    "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "random_forest": RandomForestClassifier(
        n_estimators=params["n_estimators"], max_depth=params["max_depth"], random_state=42
    ),
    "xgboost": XGBClassifier(
        n_estimators=params["n_estimators"], max_depth=4, eval_metric="logloss"
    ),
}

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("exoplanet-classifier")
client = MlflowClient()


def log_model(name, model):
    if name == "xgboost":
        return mlflow.xgboost.log_model(model, name="model")
    return mlflow.sklearn.log_model(
        model, name="model", skops_trusted_types=["sklearn.tree._tree.Tree"]
    )


def current_champion_f1():
    """F1 of the model currently aliased 'champion', or None if there is none yet."""
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except MlflowException:
        return None  # no champion registered yet
    return float(mv.tags["f1"])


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
        mlflow.log_params({k: v for k, v in params.items()})
        mlflow.log_metrics(m)
        info = log_model(name, model)
        if m["f1"] > best["f1"]:
            best = {
                "name": name, "f1": m["f1"], "model": model, "uri": info.model_uri,
                "metrics": m, "run_id": mlflow.active_run().info.run_id,
            }

# --- Champion / challenger ---
champ_f1 = current_champion_f1()
margin = params.get("min_improvement", 0.0)
promote = champ_f1 is None or best["f1"] > champ_f1 + margin

mv = mlflow.register_model(best["uri"], MODEL_NAME)
client.set_model_version_tag(MODEL_NAME, mv.version, "f1", str(best["f1"]))
client.set_model_version_tag(MODEL_NAME, mv.version, "algorithm", best["name"])

if promote:
    client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
    joblib.dump(best["model"], MODEL_PATH)
    client.log_artifact(best["run_id"], MODEL_PATH, artifact_path="joblib")
    print(f"PROMOTED v{mv.version} ({best['name']}, F1={best['f1']:.3f}); previous champion F1={champ_f1}")
else:
    champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    with tempfile.TemporaryDirectory() as tmp:
        local = client.download_artifacts(champion.run_id, "joblib/model.joblib", tmp)
        shutil.copy(local, MODEL_PATH)
    print(f"REJECTED challenger {best['name']} F1={best['f1']:.3f} <= champion F1={champ_f1:.3f}; "
          f"restored champion v{champion.version}")
with open("reports/metrics.json", "w") as f:
    json.dump({"best_model": best["name"], "promoted": bool(promote),
               "version": int(mv.version), **best["metrics"]}, f, indent=2)