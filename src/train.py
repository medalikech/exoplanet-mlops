import json

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

with open("params.yaml") as f:
    params = yaml.safe_load(f)["train"]
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
Xtr, ytr = train.drop(columns="target"), train["target"]
Xte, yte = test.drop(columns="target"), test["target"]

models = {
    "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "random_forest": RandomForestClassifier(n_estimators=params["n_estimators"],
                                            max_depth=params["max_depth"], random_state=42),
    "xgboost": XGBClassifier(n_estimators=params["n_estimators"],
                             max_depth=4, eval_metric="logloss"),
}

mlflow.set_experiment("exoplanet-classifier")
best_name, best_f1, best_model = None, -1, None
for name, model in models.items():
    with mlflow.start_run(run_name=name):
        model.fit(Xtr, ytr)
        pred, proba = model.predict(Xte), model.predict_proba(Xte)[:, 1]
        m = {"accuracy": accuracy_score(yte, pred), "f1": f1_score(yte, pred),
             "roc_auc": roc_auc_score(yte, proba)}
        mlflow.log_param("model", name)
        mlflow.log_metrics(m)
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree","xgboost.core.Booster","xgboost.sklearn.XGBClassifier",],
        )
        if m["f1"] > best_f1:
            best_name, best_f1, best_model = name, m["f1"], model

joblib.dump(best_model, "models/model.joblib")
json.dump({"best_model": best_name, "f1": best_f1}, open("reports/metrics.json", "w"))
print(f"Best: {best_name} (F1={best_f1:.3f})")