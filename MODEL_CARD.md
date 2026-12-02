# Model card: taxi tip classifier

**Task:** predict whether a card-paid NYC yellow-taxi trip receives a tip of at least 20% of the fare.
**Model:** scikit-learn Pipeline (median imputation + XGBoost), selected each cycle by ROC-AUC
from logistic regression, random forest and XGBoost. Current champion: version 4, XGBoost.
**Version / date:** <date of your final run>

## Intended use
Academic demonstration of an automated retraining and monitoring pipeline. It ranks finished
trips by tip likelihood. It is not suitable for decisions about drivers or passengers.

## Training data
NYC TLC yellow-taxi records for June 2019, 2021, 2022 and 2023: 100,000 card-paid trips per
month, sampled with a fixed seed. Trips with implausible fares, distances or durations are
removed. The label is derived from the recorded tip, which exists only for card payments.

## Performance (latest cycle, June 2023 test split)
ROC-AUC 0.610, accuracy 0.754 (trivial baseline 0.749). Across cycles ROC-AUC ranged from
0.610 to 0.633. The model has limited predictive skill.

## Known limitations
- Weak signal: most predictions stay close to the base rate (about 75%).
- Performance dropped 0.028 AUC on June 2023 data, and fares and extra charges shifted
  strongly that month. The cause was not investigated.
- Four sampled months from one city. Not validated on other periods or cities.
- Cash tips are excluded, so results do not describe all passengers.
- Pickup and dropoff zone IDs are treated as numbers, which is a simplification.

## Monitoring and retraining
Each new month: KS drift check per feature, the deployed model is re-scored on the new data,
and a challenger replaces it only if it scores higher and wins in at least 95% of bootstrap
resamples.

## Ethical notes
The data contains no personal identifiers. Tipping behavior depends on many factors not in the
data. Do not use the output to judge individuals.