import os
from datetime import UTC, datetime
import numpy as np
import xgboost as xgb
from fastapi import HTTPException
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

LOG_PATH = os.getenv("PREDICTION_LOG", "logs/predictions.csv")
app = FastAPI(title="Exoplanet Classifier")
model = joblib.load("models/model.joblib")
def log_prediction(row: dict, proba: float):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    record = pd.DataFrame([{**row, "probability": proba,
                            "timestamp": datetime.now(UTC).isoformat()}])
    record.to_csv(LOG_PATH, mode="a", header=not os.path.exists(LOG_PATH), index=False)
class Candidate(BaseModel):
    koi_period: float = Field(gt=0)
    koi_duration: float = Field(gt=0)
    koi_depth: float
    koi_prad: float
    koi_teq: float
    koi_insol: float
    koi_model_snr: float
    koi_steff: float
    koi_slogg: float
    koi_srad: float
    koi_impact: float

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(c: Candidate):
    X = pd.DataFrame([c.model_dump()])
    X = X[list(model.feature_names_in_)]
    proba = float(model.predict_proba(X)[0, 1])
    log_prediction(c.model_dump(), proba)
    return {"is_planet": proba >= 0.5, "probability": round(proba, 4)}
@app.post("/explain")
def explain(c: Candidate):
    est = model[-1]
    if not isinstance(est, xgb.XGBClassifier):
        raise HTTPException(status_code=501,
                            detail="Explanations are implemented for XGBoost models only")
    X = pd.DataFrame([c.model_dump()])[list(model.feature_names_in_)]
    Xt = model[:-1].transform(X)                       # same preprocessing as training
    contribs = est.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)[0]
    values, bias = contribs[:-1], contribs[-1]
    top = np.argsort(-np.abs(values))[:3]
    proba = float(model.predict_proba(X)[0, 1])
    return {
        "probability": round(proba, 4),
        "base_value_log_odds": round(float(bias), 3),
        "top_features": [
            {
                "feature": X.columns[i],
                "input_value": float(X.iloc[0, i]),
                "contribution_log_odds": round(float(values[i]), 3),
                "pushes_toward": "planet" if values[i] > 0 else "false positive",
            }
            for i in top
        ],
    }