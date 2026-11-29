import os
from datetime import UTC, datetime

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