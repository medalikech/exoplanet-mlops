import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Exoplanet Classifier")
model = joblib.load("models/model.joblib")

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
    proba = float(model.predict_proba(X)[0, 1])
    # append X + proba to a CSV here for monitoring (see Day 6)
    return {"is_planet": proba >= 0.5, "probability": round(proba, 4)}