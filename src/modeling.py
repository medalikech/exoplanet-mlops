from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def build_model(name: str, params: dict) -> Pipeline:
    """Every model is a Pipeline: imputation (+ scaling) + estimator."""
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if name == "logreg":
        steps += [("scaler", StandardScaler()),
                  ("model", LogisticRegression(max_iter=1000))]
    elif name == "random_forest":
        steps.append(("model", RandomForestClassifier(random_state=42, **params)))
    elif name == "xgboost":
        steps.append(("model", XGBClassifier(eval_metric="logloss", random_state=42, **params)))
    else:
        raise ValueError(f"unknown model: {name}")
    return Pipeline(steps)