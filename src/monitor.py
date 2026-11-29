import base64
import io
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp

simulate_drift = "--drift" in sys.argv
ref = pd.read_csv("data/train.csv").drop(columns="target")
live = "--live" in sys.argv
if live:
    cur = pd.read_csv("logs/predictions.csv")[ref.columns]
    if len(cur) < 100:
        sys.exit(f"Only {len(cur)} logged predictions; need at least 100 for a drift test.")
else:
    cur = pd.read_csv("data/test.csv").drop(columns="target")  
    if simulate_drift:
            cur["koi_steff"] *= 1.15
            cur["koi_depth"] *= 0.5
            cur["koi_model_snr"] *= 0.6
            cur["koi_duration"] *= 1.3
            cur["koi_prad"] *= 1.4
            cur["koi_srad"] *= 1.2
            cur["koi_insol"] *= 2.0

rows, charts = [], []
for c in ref.columns:
    r, k = ref[c].dropna(), cur[c].dropna()
    stat, p = ks_2samp(r, k)
    drifted = p < 0.05
    rows.append((c, stat, p, drifted))
    lo, hi = r.quantile([0.01, 0.99])
    fig, ax = plt.subplots(figsize=(4, 2.5))
    ax.hist(r.clip(lo, hi), bins=30, alpha=0.5, density=True, label="reference")
    ax.hist(k.clip(lo, hi), bins=30, alpha=0.5, density=True, label="current")
    ax.set_title(c + ("  [DRIFT]" if drifted else ""), color="red" if drifted else "black")
    ax.legend(fontsize=7)
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png")
    plt.close(fig)
    charts.append(base64.b64encode(buf.getvalue()).decode())

share = sum(r[3] for r in rows) / len(rows)
decision = "DRIFT DETECTED -> trigger retraining" if share > 0.3 else "No significant drift"

table = "".join(
    f"<tr style='background:{'#fdd' if d else '#dfd'}'><td>{c}</td><td>{s:.3f}</td><td>{p:.4f}</td><td>{'YES' if d else 'no'}</td></tr>"
    for c, s, p, d in rows)
imgs = "".join(f"<img src='data:image/png;base64,{b}'>" for b in charts)
html = f"""<html><body style='font-family:sans-serif'>
<h1>Data drift report</h1><h2>{decision} ({share:.0%} of features drifted)</h2>
<table border=1 cellpadding=5><tr><th>Feature</th><th>KS stat</th><th>p-value</th><th>Drift</th></tr>{table}</table>
<h3>Distributions</h3>{imgs}</body></html>"""

out = "reports/drift_report_shifted.html" if simulate_drift else "reports/drift_report_normal.html"
with open(out, "w", encoding="utf-8") as f:
    f.write(html)
print(f"{share:.0%} of features drifted -> {decision}\nSaved {out}")