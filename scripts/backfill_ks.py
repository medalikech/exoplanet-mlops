"""Add per-feature KS scores to existing reports/drift_cycleN.json files."""
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp

sys.path.insert(0, "src")
from prepare import FEATURES, clean

n = len(list(Path("data/chunks").glob("chunk_*.parquet")))
chunks = [clean(pd.read_parquet(f"data/chunks/chunk_{i}.parquet")) for i in range(1, n + 1)]
for k in range(1, n + 1):
    path = Path(f"reports/drift_cycle{k}.json")
    if not path.exists():
        continue
    cur = chunks[k - 1]
    if k == 1:
        ks = {c: 0.0 for c in FEATURES}   # cycle 1 has nothing earlier to compare with
    else:
        ref = pd.concat(chunks[: k - 1], ignore_index=True)
        ks = {c: float(ks_2samp(ref[c].dropna(), cur[c].dropna())[0]) for c in FEATURES}
    data = json.loads(path.read_text(encoding="utf-8"))
    data["ks"] = ks
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"cycle {k}: added KS scores")