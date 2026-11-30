import pandas as pd
import pandera.pandas as pa
import yaml
from sklearn.model_selection import train_test_split

FEATURES = ["trip_distance", "passenger_count", "fare_amount", "extra", "tolls_amount",
            "RatecodeID", "PULocationID", "DOLocationID", "hour", "dayofweek", "duration_min"]

SCHEMA = pa.DataFrameSchema(
    {c: pa.Column(float, nullable=True) for c in FEATURES}
    | {"target": pa.Column(int, pa.Check.isin([0, 1]))}
)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["duration_min"] = (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60
    df["hour"] = df["tpep_pickup_datetime"].dt.hour
    df["dayofweek"] = df["tpep_pickup_datetime"].dt.day_of_week
    ok = (df["fare_amount"].between(2.5, 200) & df["trip_distance"].between(0.1, 100)
          & df["duration_min"].between(1, 180))
    df = df[ok]
    out = df[FEATURES].astype(float)
    out["target"] = (df["tip_amount"] >= 0.2 * df["fare_amount"]).astype(int)
    return out.reset_index(drop=True)


def main():
    with open("params.yaml") as f:
        p = yaml.safe_load(f)["data"]
    k = p["cycle"]
    # only chunks that have "arrived" by this cycle are read
    chunks = [clean(pd.read_parquet(f"data/chunks/chunk_{i}.parquet")) for i in range(1, k + 1)]
    newest, history = chunks[-1], chunks[:-1]

    new_train, test = train_test_split(newest, test_size=p["test_size"],
                                       random_state=p["seed"], stratify=newest["target"])
    train = pd.concat(history + [new_train], ignore_index=True)
    SCHEMA.validate(train)
    reference = pd.concat(history, ignore_index=True) if history else new_train

    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)
    reference.to_csv("data/reference.csv", index=False)   # what the champion was trained on
    newest.to_csv("data/current.csv", index=False)        # the chunk that just arrived
    print(f"cycle {k}: train={len(train):,} test={len(test):,} newest chunk={len(newest):,}")


if __name__ == "__main__":
    main()