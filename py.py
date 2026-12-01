import pandas as pd

df = pd.read_parquet("data/chunks/chunk_4.parquet")
ratio = (df.tip_amount / df.fare_amount).round(2)
print(ratio.value_counts().head(10))