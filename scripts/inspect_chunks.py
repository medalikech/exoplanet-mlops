import pandas as pd
from scipy.stats import ks_2samp

print("Chunk date ranges and mean fare:")
for i in range(1, 5):
    d = pd.read_parquet(f"data/chunks/chunk_{i}.parquet")
    print(i, d.tpep_pickup_datetime.min().date(), d.tpep_pickup_datetime.max().date(),
          round(d.fare_amount.mean(), 2), f"rows={len(d):,}")

ref = pd.read_csv("data/reference.csv").drop(columns="target")
cur = pd.read_csv("data/current.csv").drop(columns="target")
print(f"\n{'feature':16s} {'KS':>6s} {'ref mean':>10s} {'new mean':>10s}")
for c in ref.columns:
    stat, _ = ks_2samp(ref[c].dropna(), cur[c].dropna())
    print(f"{c:16s} {stat:6.3f} {ref[c].mean():10.2f} {cur[c].mean():10.2f}")