import base64
import io
import json

import matplotlib
import pandas as pd
import yaml
from scipy.stats import ks_2samp

matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("params.yaml") as f:
    cfg = yaml.safe_load(f)
cycle, mcfg = cfg["data"]["cycle"], cfg["monitor"]

ref_all = pd.read_csv("data/reference.csv")
cur_all = pd.read_csv("data/current.csv")
ref, cur = ref_all.drop(columns="target"), cur_all.drop(columns="target")

rows, charts = [], []
for c in ref.columns:
    r, k = ref[c].dropna(), cur[c].dropna()
    stat, _ = ks_2samp(r, k)
    drifted = stat > mcfg["ks_threshold"]
    rows.append((c, float(stat), bool(drifted)))
    lo, hi = r.quantile([0.01, 0.99])
    fig, ax = plt.subplots(figsize=(4, 2.5))
    ax.hist(r.clip(lo, hi), bins=30, alpha=0.5, density=True, label="reference")
    ax.hist(k.clip(lo, hi), bins=30, alpha=0.5, density=True, label="new chunk")
    ax.set_title(c + ("  [DRIFT]" if drifted else ""), color="red" if drifted else "black")
    ax.legend(fontsize=7)
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png")
    plt.close(fig)
    charts.append(base64.b64encode(buf.getvalue()).decode())

share = sum(d for _, _, d in rows) / len(rows)
retrain = share > mcfg["feature_share"]
tip_ref, tip_cur = ref_all["target"].mean(), cur_all["target"].mean()
decision = "DRIFT DETECTED -> retrain recommended" if retrain else "No significant drift"

summary = {"cycle": cycle, "drift_share": share, "retrain": retrain,
           "tip_rate_reference": float(tip_ref), "tip_rate_new": float(tip_cur),
           "drifted_features": [c for c, _, d in rows if d],
           "ks": {c: s for c, s, _ in rows}}
with open("reports/drift.json", "w") as f:
    json.dump(summary, f, indent=2)

table = "".join(
    f"<tr style='background:{'#fdd' if d else '#dfd'}'><td>{c}</td><td>{s:.3f}</td>"
    f"<td>{'YES' if d else 'no'}</td></tr>" for c, s, d in rows)
imgs = "".join(f"<img src='data:image/png;base64,{b}'>" for b in charts)
html = (f"<html><body style='font-family:sans-serif'><h1>Cycle {cycle}: drift report</h1>"
        f"<h2>{decision} ({share:.0%} of features)</h2>"
        f"<p>Positive-label rate: reference {tip_ref:.1%}, new chunk {tip_cur:.1%}</p>"
        f"<table border=1 cellpadding=5><tr><th>Feature</th><th>KS statistic</th><th>Drift</th></tr>"
        f"{table}</table>{imgs}</body></html>")
with open("reports/drift_report.html", "w", encoding="utf-8") as f:
    f.write(html)
print(f"cycle {cycle}: {share:.0%} of features drifted -> {decision}; "
      f"tip rate {tip_ref:.1%} -> {tip_cur:.1%}")