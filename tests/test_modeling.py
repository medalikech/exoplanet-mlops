import os

import numpy as np
import pandas as pd
import pytest

from modeling import build_model
from prepare import FEATURES, SCHEMA, clean


def _toy(n=200, nan_frac=0.1):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    y = (X.iloc[:, 0] + rng.normal(size=n) > 0).astype(int)
    X = X.mask(rng.random(X.shape) < nan_frac)           # inject missing values
    return X, y


@pytest.mark.parametrize("name", ["logreg", "random_forest", "xgboost"])
def test_pipeline_handles_missing_values(name):
    X, y = _toy()
    params = {"n_estimators": 10} if name != "logreg" else {}
    model = build_model(name, params).fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert not np.isnan(proba).any()


def test_pipeline_uses_only_library_classes():
    """No custom classes inside the pickle, so the Docker image doesn't need src/."""
    model = build_model("xgboost", {"n_estimators": 5})
    for _, step in model.steps:
        assert type(step).__module__.split(".")[0] in {"sklearn", "xgboost"}


def test_clean_builds_target_and_features():
    t0 = pd.Timestamp("2023-01-02 18:00")
    df = pd.DataFrame({
        "tpep_pickup_datetime": [t0] * 3,
        "tpep_dropoff_datetime": [t0 + pd.Timedelta(minutes=15)] * 3,
        "passenger_count": [1, 2, 1], "trip_distance": [3.0, 2.0, 0.0],
        "RatecodeID": [1, 1, 1], "PULocationID": [1, 2, 3], "DOLocationID": [4, 5, 6],
        "payment_type": [1, 1, 1], "fare_amount": [10.0] * 3,
        "extra": [0.5] * 3, "tolls_amount": [0.0] * 3, "tip_amount": [3.0, 0.5, 5.0],
    })
    out = clean(df)
    assert len(out) == 2                      # the zero-distance trip is removed
    assert list(out["target"]) == [1, 0]
    assert list(out.columns) == FEATURES + ["target"]
    SCHEMA.validate(out)


@pytest.mark.skipif(not os.path.exists("data/train.csv"), reason="run prepare first")
def test_processed_data_contract():
    train = pd.read_csv("data/train.csv")
    assert list(train.columns) == FEATURES + ["target"]
    assert set(train["target"]) == {0, 1}