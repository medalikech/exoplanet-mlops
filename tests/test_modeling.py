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


def test_clean_keeps_only_confirmed_and_false_positive():
    df = pd.DataFrame({
        "koi_disposition": ["CONFIRMED", "FALSE POSITIVE", "CANDIDATE"],
        **{c: [1.0, 2.0, 3.0] for c in FEATURES},
    })
    out = clean(df)
    assert len(out) == 2
    assert set(out["target"]) == {0, 1}
    SCHEMA.validate(out)


def test_clean_drops_rows_without_any_measurement():
    df = pd.DataFrame({
        "koi_disposition": ["CONFIRMED", "CONFIRMED"],
        **{c: [1.0, None] for c in FEATURES},
    })
    assert len(clean(df)) == 1


@pytest.mark.skipif(not os.path.exists("data/train.csv"), reason="run prepare first")
def test_processed_data_contract():
    train = pd.read_csv("data/train.csv")
    assert list(train.columns) == FEATURES + ["target"]
    assert set(train["target"]) == {0, 1}