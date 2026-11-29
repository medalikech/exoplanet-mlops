# Exoplanet Candidate Classifier: an End-to-End MLOps Project

Classifies signals detected by NASA's Kepler telescope as **confirmed planets** or
**false positives**, so astronomers can prioritize which candidates to verify first.

![CI](https://github.com/<your-username>/exoplanet-mlops/actions/workflows/ci.yml/badge.svg)

## 1. Problem and business value
Kepler produced thousands of planet candidates, and confirming each one is slow and
expensive. A model that ranks candidates by their probability of being real lets
researchers spend telescope time where it matters most.

- **Task:** binary classification (`CONFIRMED` vs `FALSE POSITIVE`)
- **Data:** NASA Exoplanet Archive, Kepler Cumulative KOI table (~<N> usable rows)
- **Success metric:** F1-score (classes are imbalanced), plus ROC-AUC

## 2. Architecture

```mermaid
flowchart LR
    A[Raw data<br/>DVC] --> B[Validation + Prepare<br/>pandera]
    B --> C[Train 3 models<br/>MLflow tracking]
    C --> D[Best model<br/>model.joblib]
    D --> E[Docker image]
    E --> F[FastAPI service]
    F --> G[Prediction logs]
    G --> H[Drift detection<br/>KS test / Evidently]
    H -- drift above 30% --> C
    I[GitHub Actions<br/>lint, test, train, build] -.-> C
    I -.-> E
```

## 3. Tech stack

| Stage | Tool | Why |
|---|---|---|
| Code versioning | Git + GitHub | Standard, integrates with CI |
| Data versioning and pipeline | DVC | Reproducible `dvc repro` |
| Data validation | pandera | Fails the pipeline on bad data |
| Experiment tracking | MLflow | Compare runs and models |
| Serving | FastAPI + Pydantic | Fast, typed input validation |
| Containerization | Docker | Same environment everywhere |
| CI | GitHub Actions | Lint, test, retrain, build on every push |
| Testing | pytest | Data, model, and API tests |
| Monitoring | <Evidently / scipy KS test> | Detects data drift |

## 4. Quick start

```bash
git clone https://github.com/<your-username>/exoplanet-mlops.git
cd exoplanet-mlops
python -m venv .venv && .venv\Scripts\activate   # Windows
pip install -r requirements.txt
# download data into data/raw/cumulative.csv (see "Data" below)
dvc repro            # or: python src/prepare.py && python src/train.py
uvicorn api.main:app --reload     # http://localhost:8000/docs
```

Docker:
```bash
docker build -t exoplanet-api .
docker run -p 8000:8000 exoplanet-api
```

**Data:** download from the
[NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) (cumulative KOI table, CSV)
and save as `data/raw/cumulative.csv`.

## 5. Pipeline stages

1. **prepare** (`src/prepare.py`): keeps confirmed/false-positive rows, selects 11 features,
   drops nulls, **validates the schema with pandera**, then makes a stratified train/test split.
2. **train** (`src/train.py`): trains Logistic Regression, Random Forest, and XGBoost; logs
   params, metrics, and models to MLflow; saves the best by F1.
3. **serve** (`api/main.py`): `/predict`, `/health`, with Pydantic input validation.
4. **monitor** (`src/monitor.py`): compares new data with the training data.

All hyperparameters live in `params.yaml`.

## 6. Results

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression | <..> | <..> | <..> |
| Random Forest | <..> | <..> | <..> |
| XGBoost | <..> | <..> | <..> |

Best model: **<name>**.

![MLflow](docs/mlflow.png)
![API](docs/api.png)

## 7. Testing and CI/CD

Tests (`pytest`) cover three levels: **data** (schema validation in the pipeline),
**model** (F1 must exceed a minimum threshold), and **API** (health, valid and invalid input).

On every push, GitHub Actions: installs dependencies, lints with ruff, downloads the data,
**retrains the model**, runs the tests, and builds the Docker image. So CI validates the model,
not only the code.

![CI](docs/ci.png)

## 8. Monitoring and retraining strategy

`src/monitor.py` runs a Kolmogorov-Smirnov test per feature (current vs training data).
**Policy: if more than 30% of features drift (p < 0.05), retrain.**

Demo: `python src/monitor.py --drift` simulates a different telescope (hotter stars, shallower
transits). The report flags the shifted features and recommends retraining.

| No drift | Simulated drift |
|---|---|
| ![](docs/drift_normal.png) | ![](docs/drift_shifted.png) |

## 9. Limitations and future work
- Trained on Kepler only; not valid for other telescopes (e.g. TESS) without retraining.
- Retraining is triggered manually after the drift check; it could be automated with a scheduled workflow.
- The model file is not versioned in a registry; adding the MLflow Model Registry and a
  DVC remote would be the next step.
- No fairness analysis, since the data describes astronomical objects, not people.
- Cloud deployment (Render, Railway, or a VM) was out of scope; the Docker image is deployable as is.

## 10. Lessons learned
- Dependency pinning matters: version conflicts (pandas vs Evidently, Python vs XGBoost)
  broke the build and were fixed by aligning local, Docker, and CI environments.
- Validating data inside the pipeline catches problems before training.