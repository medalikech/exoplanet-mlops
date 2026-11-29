import os

import joblib
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import f1_score

os.environ["PREDICTION_LOG"] = "logs/test_predictions.csv"
from api.main import app

client = TestClient(app)
SAMPLE = {
    "koi_period": 9.5, "koi_duration": 2.9, "koi_depth": 615.8, "koi_prad": 2.26,
    "koi_teq": 793, "koi_insol": 93.6, "koi_model_snr": 35.8,
    "koi_steff": 5455, "koi_slogg": 4.47, "koi_srad": 0.92, "koi_impact": 0.15,
}

def test_health():
    assert client.get("/health").json() == {"status": "ok"}

def test_predict_valid():
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200 and 0 <= r.json()["probability"] <= 1

def test_predict_invalid_input():
    assert client.post("/predict", json={**SAMPLE, "koi_period": -1}).status_code == 422

def test_model_quality_threshold():
    test = pd.read_csv("data/test.csv")
    model = joblib.load("models/model.joblib")
    assert f1_score(test["target"], model.predict(test.drop(columns="target"))) > 0.80