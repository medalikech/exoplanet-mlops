# Model Card: Exoplanet Candidate Classifier

**Model:** <best model name>, trained with scikit-learn/XGBoost, tracked in MLflow
**Version/date:** v1.0, <date>

## Intended use
Rank Kepler planet candidates by probability of being a real planet, to help prioritize
follow-up observation. Academic demonstration project.

## Not intended for
Declaring a planet confirmed (confirmation needs further observation), or use on data from
other telescopes or pipelines.

## Training data
NASA Kepler Cumulative KOI table. Only `CONFIRMED` and `FALSE POSITIVE` rows, 11 numeric
features (orbital period, transit depth and duration, planet radius, equilibrium temperature,
insolation, SNR, stellar temperature, surface gravity, radius, impact parameter).
Rows with missing values were dropped. 80/20 stratified split, seed 42.

## Metrics (test set)
Accuracy <..>, F1 <..>, ROC-AUC <..>

## Limitations and risks
- Kepler-specific distribution; performance is expected to degrade on shifted data
  (see the drift demo).
- Dropping rows with missing values may bias the data toward better-measured stars.
- Labels come from earlier vetting and may contain errors.
- Predictions are probabilities, and the 0.5 threshold is a default, not tuned.

## Monitoring
Feature drift is checked with KS tests; retrain if more than 30% of features drift.