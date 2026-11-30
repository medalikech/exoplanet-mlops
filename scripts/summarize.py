import json
from pathlib import Path

print("| Cycle | Drift | Tip rate | Old champion AUC (new data) | New best AUC | Decision |")
print("|---|---|---|---|---|---|")
for k in range(1, 5):
    dp, mp = Path(f"reports/drift_cycle{k}.json"), Path(f"reports/metrics_cycle{k}.json")
    if not (dp.exists() and mp.exists()):
        continue
    d, m = json.loads(dp.read_text()), json.loads(mp.read_text())
    champ = (m.get("champion_metrics_on_new_data") or {}).get("roc_auc")
    champ_txt = f"{champ:.3f}" if champ is not None else "n/a"
    decision = "PROMOTED" if m["promoted"] else "REJECTED"
    print(f"| {k} | {d['drift_share']:.0%} | {d['tip_rate_reference']:.1%} → "
          f"{d['tip_rate_new']:.1%} | {champ_txt} | {m['roc_auc']:.3f} | {decision} |")