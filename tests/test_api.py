import os

# keep test requests out of the real prediction log (harmless if you don't log predictions)
os.environ["PREDICTION_LOG"] = "logs/test_predictions.csv"

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score

from api.main import app

client = TestClient(app)

SAMPLE = {
    "trip_distance": 3.2,
    "passenger_count": 1,
    "fare_amount": 16.5,
    "extra": 1.0,
    "tolls_amount": 0.0,
    "RatecodeID": 1,
    "PULocationID": 161,
    "DOLocationID": 236,
    "hour": 18,
    "dayofweek": 4,
    "duration_min": 14.0,
}

# Adjust to just below the F1 your champion actually reaches (see reports/metrics.json)
MIN_F1 = 0.74
MIN_AUC = 0.58

def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_valid():
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability"] <= 1
    assert "high_tip" in body


def test_predict_invalid_input():
    assert client.post("/predict", json={**SAMPLE, "trip_distance": -1}).status_code == 422


def test_predict_out_of_range():
    assert client.post("/predict", json={**SAMPLE, "hour": 25}).status_code == 422


def test_predict_missing_field():
    bad = {k: v for k, v in SAMPLE.items() if k != "fare_amount"}
    assert client.post("/predict", json=bad).status_code == 422


def test_explain():
    r = client.post("/explain", json=SAMPLE)
    if r.status_code == 501:
        pytest.skip("champion is not an XGBoost model")
    body = r.json()
    assert r.status_code == 200
    assert len(body["top_features"]) == 3
    assert 0 <= body["probability"] <= 1



def test_model_quality_threshold():
    test = pd.read_csv("data/test.csv")
    model = joblib.load("models/model.joblib")
    proba = model.predict_proba(test.drop(columns="target"))[:, 1]
    assert roc_auc_score(test["target"], proba) > MIN_AUC


def test_model_info():
    r = client.get("/model-info")
    assert r.status_code == 200 and "version" in r.json()