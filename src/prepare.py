import pandas as pd
import pandera.pandas as pa
import yaml
from sklearn.model_selection import train_test_split

FEATURES = ["koi_period","koi_duration","koi_depth","koi_prad","koi_teq",
            "koi_insol","koi_model_snr","koi_steff","koi_slogg","koi_srad","koi_impact"]

def main():
    with open("params.yaml") as f:
     p = yaml.safe_load(f)["data"]
    df = pd.read_csv(p["raw_path"])
    df = df[df["koi_disposition"].isin(["CONFIRMED", "FALSE POSITIVE"])]
    df = df[FEATURES + ["koi_disposition"]].dropna()
    df["target"] = (df["koi_disposition"] == "CONFIRMED").astype(int)
    df = df.drop(columns="koi_disposition")

    # Data validation: fail the pipeline if data is bad
    schema = pa.DataFrameSchema({c: pa.Column(float, nullable=False) for c in FEATURES}
                                | {"target": pa.Column(int, pa.Check.isin([0, 1]))})
    schema.validate(df)

    train, test = train_test_split(df, test_size=p["test_size"],
                                   random_state=p["seed"], stratify=df["target"])
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)

if __name__ == "__main__":
    main()