# Taxi Tip MLOps: continuous training on monthly data

![CI](https://github.com/medalikech/taxi-tip-mlops/actions/workflows/ci.yml/badge.svg)

A machine-learning system that predicts whether a card-paying NYC taxi passenger tips
**20% or more**, and keeps itself up to date as new monthly data arrives. The model is
deliberately simple. The project is about the lifecycle around it: data versioning, automated
retraining, safe model release, drift monitoring, serving and testing.

![Dashboard](docs/dashboard_home.png)

## 1. Problem and data

- **Task:** binary classification, `tip_amount >= 20% of fare_amount`, for credit-card trips
  (cash tips are not recorded).
- **Data:** NYC TLC yellow-taxi trip records, four months (June 2019, 2021, 2022, 2023),
  100,000 sampled card trips each, 400,000 rows in total. Each month is one **cycle**.
- **Features (11):** distance, passenger count, fare, extra charges, tolls, rate code,
  pickup and dropoff zone, hour, day of week, trip duration.
- **Metric:** ROC-AUC, because about 76% of trips are positive, so accuracy and F1 look
  good even for a model that always answers "high tip".

## 2. How a cycle works

```mermaid
flowchart LR
    A[New month of trips] --> B[Version data<br/>DVC]
    B --> C[Drift check<br/>KS test per feature]
    B --> D[Score live champion<br/>on the new data]
    D --> E[Train 3 challengers<br/>MLflow tracking]
    E --> F{Reliably better?<br/>bootstrap gate}
    F -- yes --> G[Promote to champion<br/>MLflow registry]
    F -- no --> H[Keep current champion]
    G --> I[API + Docker]
    H --> I
    I --> J[Dashboard]
    I -.-> A
```

Each cycle trains on all earlier months plus 80% of the new one, and tests on the
remaining 20% of the **newest** month. The live champion is re-scored on that same test set,
so the comparison is fair.

## 3. Results

| Cycle | Month | Features changed | Tip rate | Live model on new month | Best new model | Win rate | Decision |
|---|---|---|---|---|---|---|---|
| 1 | Jun 2019 | 0% | 76.3% | n/a | 0.628 | n/a | Promoted |
| 2 | Jun 2021 | 0% | 76.3% → 78.6% | 0.626 | 0.633 | 100% | Promoted |
| 3 | Jun 2022 | 0% | 77.5% → 78.6% | 0.628 | 0.633 | 100% | Promoted |
| 4 | Jun 2023 | 18% (fare, extra) | 77.8% → 74.9% | 0.605 | 0.610 | 99% | Promoted |

Values are ROC-AUC. "Win rate" is the share of bootstrap resamples of the test set where the
challenger beats the champion.

**Findings, stated plainly**

1. **The task has weak signal.** ROC-AUC is about 0.61 to 0.63 (0.5 = guessing), and accuracy
   is close to the trivial baseline. The pipeline is the contribution, not the model.
2. **Cycle 4 shows real degradation.** On June 2023 the deployed model lost 0.028 AUC
   compared with when it was released, and the pipeline raised an alert. Retraining recovered
   only part of it. I did not investigate the cause.
3. **Two monitoring signals disagree in cycle 4.** The share-based drift rule stayed quiet
   (2 of 11 features, below the 30% threshold) even though `fare_amount` (score 0.26) and
   `extra` (0.21) shifted strongly. The performance check caught the problem. Using both is
   more reliable than either alone.
4. **A reliable win is not necessarily a large one.** Cycles 2 and 3 improved AUC by about
   0.005 to 0.007. The bootstrap gate reports 100% because both models are scored on the same
   rows, so it shows the ranking is stable, not that the gain is practically important.

## 4. Quick start

```bash
git clone https://github.com/medalikech/taxi-tip-mlops.git
cd taxi-tip-mlops
python -m venv .venv && .venv\Scripts\activate        # Windows
pip install -r requirements.txt
python src/make_chunks.py        # downloads and samples the four months (fixed seed)
dvc repro --force                # runs the pipeline for the cycle set in params.yaml
```

The Windows helper `scripts/run_cycle.ps1 -Cycle N` also commits and tags each cycle, and
`python scripts/summarize.py` prints the results table.

Full stack (API, MLflow server, dashboard):

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| Prediction API docs | http://localhost:8001/docs |
| MLflow | http://localhost:5000 |
| Dashboard | http://localhost:8501 |

## 5. Tech stack

| Stage | Tool | Why |
|---|---|---|
| Code | Git + GitHub | History and CI |
| Data and pipeline | DVC (`dvc.yaml`, `params.yaml`) | Reproducible stages, versioned data chunks |
| Validation | pandera | Fails the pipeline on malformed data |
| Modeling | scikit-learn Pipeline + XGBoost | Imputation lives inside the model, so training and serving cannot diverge |
| Tuning | Optuna (nested MLflow runs) | Cross-validated, never touches the test set |
| Tracking and registry | MLflow | Runs, versions and the `champion` alias |
| Serving | FastAPI + Pydantic | `/predict`, `/explain`, `/model-info`, typed validation |
| Packaging | Docker, docker-compose | Same environment everywhere |
| Monitoring | KS test per feature (SciPy) | Early-warning drift signal |
| UI | Streamlit | Plain-language dashboard |
| CI | GitHub Actions, ruff, pytest + coverage | Lint, rebuild data, retrain, test, build image |

## 6. Testing and CI

Tests cover the API (valid, invalid and missing input), the model (minimum AUC), the cleaning
function, the pipeline's handling of missing values, and the processed-data contract.
Coverage covers `api`, `modeling` and `prepare`. The scripts `train.py`, `tune.py` and
`monitor.py` run as pipeline stages and are not measured.

On every push, CI installs dependencies, lints, rebuilds the data chunks, **retrains the
model**, runs the tests with a coverage gate, and builds the Docker image.

## 7. Release and monitoring rules

- **Promotion:** the challenger must beat the champion's AUC on the new test set **and** win in
  at least 95% of bootstrap resamples. The 95% is a design choice, not a tuned value.
- **Drift:** KS statistic above 0.10 marks a feature as changed. With 100,000 rows a p-value
  would flag almost everything, so an effect-size threshold is used instead. Retraining is
  recommended when more than 30% of features change.
- **Performance alert:** raised when the live model's AUC on the new month falls more than
  0.015 below its AUC at promotion.

## 8. Limitations

- Weak predictive signal, as described above.
- The four months are downloaded up front and revealed one per cycle, which **simulates**
  arrival. In production, new data would arrive over time.
- Consecutive cycles are tested on different months, so score changes mix model aging with
  month difficulty.
- The MLflow registry lives in a local Docker volume, so it is not shared across machines.
- The API image contains the model copied at build time and does not read the registry.
- Predictions are not logged, so there is no live-traffic monitoring.
- No authentication on the API, and no cloud deployment.

## 9. Lessons learned

- Dependency versions break things: XGBoost needed Python 3.12, Evidently conflicted with
  pandas 3, and a frozen requirements file carried a Windows-only package into CI.
- Check the metric against a trivial baseline before trusting it.
- Compare a challenger against the champion **on the same data**, not against a stored score.
- A statistically reliable improvement can still be small.

![MLflow registry](docs/mlflow_models.png)
![Drift, cycle 4](docs/drift_cycle4.png)