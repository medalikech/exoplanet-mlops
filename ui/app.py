"""Project dashboard: cycles, drift, data explorer, live predictions."""
import json
import os
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

API_URL = os.getenv("API_URL", "http://localhost:8000")
API_PUBLIC_URL = os.getenv("API_PUBLIC_URL", API_URL)
MLFLOW_URL = os.getenv("MLFLOW_URL", "http://localhost:5000")
REPORTS = Path("reports")
CHUNKS = Path("data/chunks")

st.set_page_config(page_title="Taxi Tip MLOps", page_icon="🚕", layout="wide")


@st.cache_data(ttl=60)
def load_cycles() -> pd.DataFrame:
    rows = []
    for k in range(1, 21):
        dp, mp = REPORTS / f"drift_cycle{k}.json", REPORTS / f"metrics_cycle{k}.json"
        if not (dp.exists() and mp.exists()):
            continue
        d = json.loads(dp.read_text())
        m = json.loads(mp.read_text())
        champ = (m.get("champion_metrics_on_new_data") or {}).get("roc_auc")
        rows.append(
            {
                "cycle": k,
                "model": m["best_model"],
                "champion_auc": champ,
                "new_auc": m["roc_auc"],
                "baseline_acc": m["trivial_baseline_accuracy"],
                "accuracy": m["accuracy"],
                "decision": "PROMOTED" if m["promoted"] else "REJECTED",
                "drift_share": d["drift_share"],
                "drifted": ", ".join(d["drifted_features"]) or "-",
                "tip_rate_ref": d["tip_rate_reference"],
                "tip_rate_new": d["tip_rate_new"],
            }
        )
    return pd.DataFrame(rows)


@st.cache_data
def load_chunk(i: int) -> pd.DataFrame:
    df = pd.read_parquet(CHUNKS / f"chunk_{i}.parquet")
    delta = df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
    df["duration_min"] = delta.dt.total_seconds() / 60
    df["hour"] = df["tpep_pickup_datetime"].dt.hour
    df["high_tip"] = (df["tip_amount"] >= 0.2 * df["fare_amount"]).astype(int)
    df["month"] = df["tpep_pickup_datetime"].dt.strftime("%Y-%m").iloc[0]
    return df


def api_health() -> bool:
    try:
        return httpx.get(f"{API_URL}/health", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


# ---------- sidebar ----------
st.sidebar.title("🚕 Taxi Tip MLOps")
st.sidebar.caption("Predict whether a card trip is tipped at least 20%.")
st.sidebar.markdown("**API:** " + ("🟢 online" if api_health() else "🔴 offline"))
st.sidebar.link_button("MLflow experiments", MLFLOW_URL)
st.sidebar.link_button("API docs", f"{API_PUBLIC_URL}/docs")

cycles = load_cycles()
tab_over, tab_cycles, tab_drift, tab_data, tab_pred = st.tabs(
    ["Overview", "Cycles", "Drift reports", "Data explorer", "Predict"]
)

# ---------- overview ----------
with tab_over:
    st.header("Continuous training on monthly data chunks")
    if cycles.empty:
        st.warning("No cycle reports found. Run scripts/run_cycle.ps1 first.")
    else:
        last = cycles.iloc[-1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Cycles run", int(last["cycle"]))
        c2.metric("Best model", last["model"])
        c3.metric("ROC-AUC (latest)", f"{last['new_auc']:.3f}")
        c4.metric("Feature drift (latest)", f"{last['drift_share']:.0%}")
        st.info(
            "Each cycle: a new month of trips arrives, the data is versioned (DVC), "
            "drift is checked, the deployed champion is re-scored on the new data, "
            "and a challenger is promoted only if it scores better (MLflow registry)."
        )
        st.caption(
            "Honest note: the task has weak signal. ROC-AUC is about 0.6 "
            "(0.5 = no skill) and accuracy is close to the trivial baseline."
        )

# ---------- cycles ----------
with tab_cycles:
    if cycles.empty:
        st.warning("No cycle reports found.")
    else:
        st.dataframe(cycles.set_index("cycle"))
        left, right = st.columns(2)
        with left:
            st.subheader("ROC-AUC per cycle")
            st.line_chart(cycles.set_index("cycle")[["champion_auc", "new_auc"]])
            st.caption("champion_auc: deployed model scored on the new chunk.")
        with right:
            st.subheader("Share of drifted features")
            st.bar_chart(cycles.set_index("cycle")["drift_share"])
        st.subheader("Positive-label rate (tip >= 20%)")
        st.line_chart(cycles.set_index("cycle")[["tip_rate_ref", "tip_rate_new"]])

# ---------- drift reports ----------
with tab_drift:
    if cycles.empty:
        st.warning("No cycle reports found.")
    else:
        k = st.selectbox("Cycle", cycles["cycle"].tolist(), index=len(cycles) - 1)
        row = cycles[cycles["cycle"] == k].iloc[0]
        st.write(f"Drifted features: **{row['drifted']}**  |  decision: **{row['decision']}**")
        html_path = REPORTS / f"drift_report_cycle{k}.html"
        if html_path.exists():
            components.html(html_path.read_text(encoding="utf-8"), height=900, scrolling=True)
        else:
            st.warning(f"{html_path} not found.")

# ---------- data explorer ----------
with tab_data:
    files = sorted(CHUNKS.glob("chunk_*.parquet"))
    if not files:
        st.warning("No chunks found. Run src/make_chunks.py or dvc pull.")
    else:
        data = {}
        for i in range(1, len(files) + 1):
            df = load_chunk(i)
            data[f"{i}: {df['month'].iloc[0]}"] = df
        summary = pd.DataFrame(
            {
                "rows": {k: len(v) for k, v in data.items()},
                "mean fare": {k: v["fare_amount"].mean() for k, v in data.items()},
                "mean distance": {k: v["trip_distance"].mean() for k, v in data.items()},
                "tip rate": {k: v["high_tip"].mean() for k, v in data.items()},
            }
        )
        st.subheader("The four chunks")
        st.dataframe(summary)

        feat = st.selectbox(
            "Compare a feature across chunks",
            ["fare_amount", "trip_distance", "duration_min", "extra", "hour"],
        )
        pooled = pd.concat([v[feat] for v in data.values()])
        lo, hi = pooled.quantile([0.01, 0.99])
        bins = np.linspace(lo, hi, 41)
        centers = ((bins[:-1] + bins[1:]) / 2).round(2)
        curves = {
            name: np.histogram(v[feat].clip(lo, hi), bins=bins, density=True)[0]
            for name, v in data.items()
        }
        st.line_chart(pd.DataFrame(curves, index=centers))

        pick = st.selectbox("Sample rows from", list(data))
        st.dataframe(data[pick].drop(columns=["month"]).sample(20, random_state=0))

# ---------- predict ----------
with tab_pred:
    st.subheader("Try the deployed model")
    with st.form("trip"):
        a, b, c = st.columns(3)
        trip_distance = a.number_input("Distance (miles)", 0.1, 100.0, 3.2)
        fare_amount = b.number_input("Fare ($)", 0.5, 300.0, 16.5)
        duration_min = c.number_input("Duration (min)", 1.0, 180.0, 14.0)
        extra = a.number_input("Extra ($)", 0.0, 20.0, 1.0)
        tolls_amount = b.number_input("Tolls ($)", 0.0, 100.0, 0.0)
        passenger_count = c.number_input("Passengers", 0, 9, 1)
        pu = a.number_input("Pickup zone ID", 1, 265, 161)
        do = b.number_input("Dropoff zone ID", 1, 265, 236)
        rate = c.number_input("Rate code", 1, 6, 1)
        hour = a.number_input("Hour of day", 0, 23, 18)
        dow = b.number_input("Day of week (0=Mon)", 0, 6, 4)
        go = st.form_submit_button("Predict")
    if go:
        payload = {
            "trip_distance": trip_distance, "passenger_count": passenger_count,
            "fare_amount": fare_amount, "extra": extra, "tolls_amount": tolls_amount,
            "RatecodeID": rate, "PULocationID": pu, "DOLocationID": do,
            "hour": hour, "dayofweek": dow, "duration_min": duration_min,
        }
        try:
            r = httpx.post(f"{API_URL}/predict", json=payload, timeout=10)
            r.raise_for_status()
            p = r.json()["probability"]
            st.metric("Probability of a 20%+ tip", f"{p:.1%}")
            st.progress(min(max(p, 0.0), 1.0))
            e = httpx.post(f"{API_URL}/explain", json=payload, timeout=10)
            if e.status_code == 200:
                st.write("Top factors (log-odds contribution):")
                st.dataframe(pd.DataFrame(e.json()["top_features"]))
        except httpx.HTTPError as err:
            st.error(f"API call failed: {err}. Start the API (uvicorn or docker compose).")