# scripts/simulate_traffic.py  (API must be running)
import httpx
import pandas as pd

df = pd.read_csv("data/test.csv").drop(columns="target").sample(200, random_state=1)
df["koi_steff"] *= 1.15
df["koi_depth"] *= 0.5
for row in df.to_dict(orient="records"):
    httpx.post("http://localhost:8000/predict", json=row)