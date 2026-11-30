import os
import urllib.request

import pandas as pd

URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{ym}.parquet"
MONTHS = ["2023-01", "2023-02", "2023-03", "2023-04"]   # see the note on drift below
N = 100_000
COLS = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "passenger_count", "trip_distance",
        "RatecodeID", "PULocationID", "DOLocationID", "payment_type",
        "fare_amount", "extra", "tolls_amount", "tip_amount"]

os.makedirs("data/chunks", exist_ok=True)
for i, ym in enumerate(MONTHS, 1):
    tmp = f"data/chunks/_raw_{ym}.parquet"
    urllib.request.urlretrieve(URL.format(ym=ym), tmp)
    df = pd.read_parquet(tmp, columns=COLS)
    df = df[(df["payment_type"] == 1) & (df["tpep_pickup_datetime"].dt.strftime("%Y-%m") == ym)]
    df.sample(N, random_state=42).to_parquet(f"data/chunks/chunk_{i}.parquet", index=False)
    os.remove(tmp)
    print(f"chunk_{i} <- {ym}")