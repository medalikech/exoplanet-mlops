"""Taxi Tip MLOps dashboard: a plain-language view of the whole project."""
import json
import os
from pathlib import Path

import altair as alt
import httpx
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

API_URL = os.getenv("API_URL", "http://localhost:8001")
API_PUBLIC_URL = os.getenv("API_PUBLIC_URL", API_URL)
MLFLOW_URL = os.getenv("MLFLOW_URL", "http://localhost:5000")
REPORTS = Path("reports")
CHUNKS = Path("data/chunks")

# Alert rules (keep in sync with params.yaml)
KS_THRESHOLD = 0.10        # a feature "changed" when its KS score is above this
DRIFT_SHARE_ALERT = 0.30   # alert when more than 30% of features changed
AUC_DROP_ALERT = 0.015     # alert when the live model loses more than this

FRIENDLY = {
    "trip_distance": "Trip distance", "passenger_count": "Passengers",
    "fare_amount": "Fare", "extra": "Extra charges", "tolls_amount": "Tolls",
    "RatecodeID": "Rate type", "PULocationID": "Pickup zone",
    "DOLocationID": "Dropoff zone", "hour": "Hour of day",
    "dayofweek": "Day of week", "duration_min": "Trip duration",
}

PRESETS = {
    "Short city hop": dict(trip_distance=1.1, fare_amount=8.0, duration_min=7.0, extra=0.5,
                           tolls_amount=0.0, passenger_count=1, PULocationID=161,
                           DOLocationID=237, RatecodeID=1, hour=13, dayofweek=2),
    "Evening ride": dict(trip_distance=3.2, fare_amount=16.5, duration_min=14.0, extra=1.0,
                         tolls_amount=0.0, passenger_count=1, PULocationID=161,
                         DOLocationID=236, RatecodeID=1, hour=18, dayofweek=4),
    "Airport run": dict(trip_distance=17.5, fare_amount=62.0, duration_min=38.0, extra=1.0,
                        tolls_amount=6.55, passenger_count=2, PULocationID=161,
                        DOLocationID=132, RatecodeID=2, hour=16, dayofweek=4),
    "Late night": dict(trip_distance=6.0, fare_amount=24.0, duration_min=18.0, extra=1.0,
                       tolls_amount=0.0, passenger_count=1, PULocationID=79,
                       DOLocationID=48, RatecodeID=1, hour=2, dayofweek=5),
}

st.set_page_config(page_title="Taxi Tip MLOps", page_icon="🚕", layout="wide")
st.markdown(
    """
    <style>
    .hero {background: linear-gradient(135deg, #FFD84D, #FFB703); padding: 1.5rem 1.8rem;
           border-radius: 16px; color: #1B1F3B; margin-bottom: 1rem;}
    .hero h1 {margin: 0; font-size: 2rem; color: #1B1F3B;}
    .hero p {margin: .4rem 0 0; font-size: 1.05rem;}
    .pill {padding: .15rem .75rem; border-radius: 999px; font-weight: 600; font-size: .85rem;}
    .pill.ok {background: #DFF5E3; color: #176B2C;}
    .pill.warn {background: #FFF0C2; color: #7A5300;}
    .pill.bad {background: #FDE0E0; color: #9B1C1C;}
    .pill.info {background: #E3ECFB; color: #1F3F8F;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- data loading ----------
@st.cache_data(ttl=30)
def load_cycles() -> pd.DataFrame:
    rows, champ_ref = [], None
    for k in range(1, 21):
        dp, mp = REPORTS / f"drift_cycle{k}.json", REPORTS / f"metrics_cycle{k}.json"
        if not (dp.exists() and mp.exists()):
            continue
        d = json.loads(dp.read_text(encoding="utf-8"))
        m = json.loads(mp.read_text(encoding="utf-8"))
        champ = (m.get("champion_metrics_on_new_data") or {}).get("roc_auc")
        rows.append({
            "cycle": k, "model": m["best_model"], "promoted": bool(m["promoted"]),
            "champion_auc": champ, "champion_ref": champ_ref, "new_auc": m["roc_auc"],
            "accuracy": m["accuracy"], "baseline": m["trivial_baseline_accuracy"],
            "drift_share": d["drift_share"], "drifted": d["drifted_features"],
            "tip_ref": d["tip_rate_reference"], "tip_new": d["tip_rate_new"],
            "ks": d.get("ks"),
        })
        if m["promoted"]:
            champ_ref = m["roc_auc"]
    df = pd.DataFrame(rows)
    if not df.empty:
        df["champion_drop"] = df["champion_ref"] - df["champion_auc"]
    return df


@st.cache_data
def month_label(i: int) -> str:
    p = CHUNKS / f"chunk_{i}.parquet"
    if not p.exists():
        return f"Chunk {i}"
    s = pd.read_parquet(p, columns=["tpep_pickup_datetime"])["tpep_pickup_datetime"]
    return s.iloc[0].strftime("%b %Y")


@st.cache_data
def load_chunk(i: int) -> pd.DataFrame:
    df = pd.read_parquet(CHUNKS / f"chunk_{i}.parquet")
    df["duration_min"] = (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
                          ).dt.total_seconds() / 60
    df["hour"] = df["tpep_pickup_datetime"].dt.hour
    df["high_tip"] = (df["tip_amount"] >= 0.2 * df["fare_amount"]).astype(int)
    return df


def api_ok() -> bool:
    try:
        spec = httpx.get(f"{API_URL}/openapi.json", timeout=2).json()
        return "/predict" in spec.get("paths", {})
    except (httpx.HTTPError, ValueError):
        return False


def status(row) -> tuple[str, str, str]:
    """Traffic-light health for one cycle: (level, label, plain-language reason)."""
    if row["cycle"] == 1:
        return "info", "Baseline", "First model trained. There is nothing to compare it with yet."
    flags = []
    if row["drift_share"] > DRIFT_SHARE_ALERT:
        flags.append("many input features changed")
    if pd.notna(row["champion_drop"]) and row["champion_drop"] > AUC_DROP_ALERT:
        flags.append("the live model got worse on the new month")
    if not flags:
        return "ok", "Healthy", "Inputs look like before and the live model held up."
    level = "bad" if len(flags) == 2 else "warn"
    label = "Action needed" if level == "bad" else "Needs attention"
    return level, label, "Reason: " + " and ".join(flags) + "."


def pill(level: str, label: str) -> str:
    return f'<span class="pill {level}">{label}</span>'


cycles = load_cycles()

# ---------- sidebar ----------
st.sidebar.title("🚕 Taxi Tip MLOps")
st.sidebar.caption("An automated machine-learning system that keeps itself up to date.")
st.sidebar.markdown("**Prediction service:** " + ("🟢 online" if api_ok() else "🔴 offline"))
if not cycles.empty:
    lvl, lab, _ = status(cycles.iloc[-1])
    st.sidebar.markdown("**Model health:** " + pill(lvl, lab), unsafe_allow_html=True)
st.sidebar.divider()
st.sidebar.link_button("Experiment tracking (MLflow)", MLFLOW_URL)
st.sidebar.link_button("API documentation", f"{API_PUBLIC_URL}/docs")

tab_home, tab_cycles, tab_drift, tab_data, tab_try, tab_help = st.tabs(
    ["🏠 Home", "🔁 Cycles", "🌊 Drift", "📊 Data", "🎯 Try it", "❓ Help"]
)
def deployed_model():
    try:
        return httpx.get(f"{API_URL}/model-info", timeout=2).json()
    except (httpx.HTTPError, ValueError):
        return None

info = deployed_model()
if info and info.get("version") != "unknown":
    st.sidebar.markdown(f"**Deployed model:** v{info['version']} ({info.get('algorithm')})")

# ---------- home ----------
with tab_home:
    st.markdown(
        """<div class="hero"><h1>Will this taxi ride get a good tip?</h1>
        <p>A model predicts whether a card-paying passenger tips 20% or more. The real
        story is the system around it, which retrains, checks and releases the model
        automatically, month after month.</p></div>""",
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1.container(border=True):
        st.markdown("#### 1. The question")
        st.write("Given a finished trip (distance, fare, time, zones), how likely is a "
                 "tip of at least 20% of the fare?")
    with c2.container(border=True):
        st.markdown("#### 2. The method")
        st.write("Four months of NYC taxi data arrive one at a time. Each month the system "
                 "checks the data, tests the live model, and trains a replacement.")
    with c3.container(border=True):
        st.markdown("#### 3. The honest result")
        st.write("Tips are hard to predict from trip data. The model is only slightly "
                 "better than guessing, and we show that openly.")

    if cycles.empty:
        st.warning("No cycle reports found yet. Run scripts/run_cycle.ps1 first.")
    else:
        last = cycles.iloc[-1]
        lvl, lab, why = status(last)
        {"ok": st.success, "warn": st.warning, "bad": st.error, "info": st.info}[lvl](
            f"**Latest cycle ({int(last['cycle'])}, {month_label(int(last['cycle']))}): "
            f"{lab}.** {why}"
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Cycles completed", int(last["cycle"]))
        m2.metric("Live model type", last["model"])
        m3.metric("Skill score (ROC-AUC)", f"{last['new_auc']:.3f}",
                  help="0.5 means guessing, 1.0 means perfect.")
        m4.metric("Inputs that changed", f"{last['drift_share']:.0%}",
                  help="Share of input features whose distribution moved noticeably.")

    st.subheader("What happens every cycle")
    st.graphviz_chart(
        """digraph {
        rankdir=LR; bgcolor="transparent";
        node [shape=box, style="rounded,filled", fillcolor="#FFF1BF", color="#E0A800",
              fontname="Helvetica", fontsize=11];
        a [label="New month\\nof trips"]; b [label="Version the data\\n(DVC)"];
        c [label="Check for\\nchanges (drift)"]; d [label="Score the\\nlive model"];
        e [label="Train\\nnew models"]; f [label="Release only\\nif better (MLflow)"];
        g [label="Serve predictions\\n(API + Docker)"];
        a -> b -> c -> d -> e -> f -> g; g -> a [style=dashed, label="next month"];
        }"""
    )

# ---------- cycles ----------
with tab_cycles:
    st.header("Results by cycle")
    st.caption("Each cycle adds one month of data. The skill score is ROC-AUC: "
               "0.5 = guessing, 1.0 = perfect.")
    if cycles.empty:
        st.warning("No cycle reports found.")
    else:
        for _, r in cycles.iterrows():
            lvl, lab, why = status(r)
            with st.container(border=True):
                h1, h2 = st.columns([3, 1])
                h1.markdown(f"### Cycle {int(r['cycle'])}: {month_label(int(r['cycle']))}")
                h2.markdown(pill(lvl, lab), unsafe_allow_html=True)
                a, b, c, d = st.columns(4)
                a.metric("Live model on new month",
                         "n/a" if pd.isna(r["champion_auc"]) else f"{r['champion_auc']:.3f}")
                b.metric("Best new model", f"{r['new_auc']:.3f}")
                c.metric("Inputs changed", f"{r['drift_share']:.0%}")
                d.metric("Decision", "Released" if r["promoted"] else "Kept old model")
                st.caption(why)

        st.subheader("Skill score over time")
        long = cycles.melt("cycle", ["champion_auc", "new_auc"],
                           var_name="series", value_name="auc").dropna()
        long["series"] = long["series"].map({"champion_auc": "Live model on the new month",
                                             "new_auc": "Best new model"})
        st.altair_chart(
            alt.Chart(long).mark_line(point=True).encode(
                x=alt.X("cycle:O", title="Cycle"),
                y=alt.Y("auc:Q", scale=alt.Scale(domain=[0.5, 0.7]), title="ROC-AUC"),
                color=alt.Color("series:N", title=None),
            ).properties(height=300)
        )
        st.caption("A gap where the live model falls below the new model means "
                   "retraining on fresh data was worth it.")

# ---------- drift ----------
with tab_drift:
    st.header("Is the data changing?")
    st.write("**Drift** means new data looks different from the data the model learned "
             "from. We compare each input feature, and give it a score from 0 (identical) "
             "to 1 (completely different). Above the dashed line counts as changed.")
    if cycles.empty:
        st.warning("No cycle reports found.")
    else:
        k = st.selectbox("Cycle", cycles["cycle"].tolist(), index=len(cycles) - 1,
                         format_func=lambda x: f"Cycle {x} ({month_label(x)})")
        row = cycles[cycles["cycle"] == k].iloc[0]
        lvl, lab, why = status(row)
        st.markdown(pill(lvl, lab) + f" &nbsp; {why}", unsafe_allow_html=True)
        a, b = st.columns(2)
        a.metric("Tip rate before", f"{row['tip_ref']:.1%}")
        b.metric("Tip rate this month", f"{row['tip_new']:.1%}",
                 f"{(row['tip_new'] - row['tip_ref']) * 100:+.1f} pts", delta_color="off")
        ks = row["ks"] if isinstance(row["ks"], dict) else None
        if ks:
            kdf = pd.DataFrame({"feature": [FRIENDLY.get(f, f) for f in ks],
                                "score": list(ks.values())})
            bars = alt.Chart(kdf).mark_bar().encode(
                x=alt.X("score:Q", title="How different (0 = same, 1 = totally different)"),
                y=alt.Y("feature:N", sort="-x", title=None),
                color=alt.condition(alt.datum.score > KS_THRESHOLD,
                                    alt.value("#D64545"), alt.value("#4C78A8")),
            )
            rule = alt.Chart(pd.DataFrame({"x": [KS_THRESHOLD]})).mark_rule(
                strokeDash=[5, 4], color="#444").encode(x="x:Q")
            st.altair_chart((bars + rule).properties(height=320))
        else:
            st.info("Per-feature scores are not stored for this cycle. "
                    "Run `python scripts/backfill_ks.py`.")
        if row["drifted"]:
            st.write("Features that changed: **"
                     + ", ".join(FRIENDLY.get(f, f) for f in row["drifted"]) + "**")
        html_path = REPORTS / f"drift_report_cycle{k}.html"
        if html_path.exists():
            with st.expander("Full detailed report (histograms for every feature)"):
                components.html(html_path.read_text(encoding="utf-8"), height=900,
                                scrolling=True)

# ---------- data ----------
with tab_data:
    st.header("The data")
    files = sorted(CHUNKS.glob("chunk_*.parquet"))
    if not files:
        st.warning("No data chunks found. Run src/make_chunks.py or `dvc pull`.")
    else:
        n = len(files)
        data = {i: load_chunk(i) for i in range(1, n + 1)}
        months = {i: month_label(i) for i in data}
        summary = pd.DataFrame({
            "Month": [months[i] for i in data],
            "Trips": [len(d) for d in data.values()],
            "Average fare ($)": [round(d["fare_amount"].mean(), 2) for d in data.values()],
            "Average distance (mi)": [round(d["trip_distance"].mean(), 2) for d in data.values()],
            "Tipped 20%+": [round(d["high_tip"].mean(), 3) for d in data.values()],
        })
        st.write(f"{sum(len(d) for d in data.values()):,} card-paid NYC yellow-taxi trips, "
                 "sampled from four months. Each month is one cycle.")
        st.dataframe(summary.set_index("Month"))
        st.subheader("Average fare by month")
        st.altair_chart(alt.Chart(summary).mark_bar(color="#FFB703").encode(
            x=alt.X("Month:N", sort=None), y="Average fare ($):Q").properties(height=260))

        feat = st.selectbox("Compare how a feature is spread across months",
                            ["fare_amount", "trip_distance", "duration_min", "extra", "hour"],
                            format_func=lambda f: FRIENDLY.get(f, f))
        pooled = pd.concat([d[feat] for d in data.values()])
        lo, hi = pooled.quantile([0.01, 0.99])
        bins = np.linspace(lo, hi, 41)
        centers = (bins[:-1] + bins[1:]) / 2
        frames = []
        for i, d in data.items():
            h, _ = np.histogram(d[feat].clip(lo, hi), bins=bins, density=True)
            frames.append(pd.DataFrame({"x": centers, "density": h, "month": months[i]}))
        st.altair_chart(alt.Chart(pd.concat(frames)).mark_line().encode(
            x=alt.X("x:Q", title=FRIENDLY.get(feat, feat)),
            y=alt.Y("density:Q", title="Share of trips"),
            color=alt.Color("month:N", title="Month")).properties(height=300))
        with st.expander("Look at raw sample rows"):
            pick = st.selectbox("Month", list(data), format_func=lambda i: months[i])
            cols = ["tpep_pickup_datetime", "trip_distance", "fare_amount", "tip_amount",
                    "PULocationID", "DOLocationID"]
            st.dataframe(data[pick][cols].sample(20, random_state=0))

# ---------- try it ----------
with tab_try:
    st.header("Try the live model")
    st.write("Pick an example ride or change the numbers, then ask the model.")
    preset = st.radio("Start from", list(PRESETS), horizontal=True)
    v = PRESETS[preset]

    def key(name: str) -> str:
        return f"{preset}-{name}"

    a, b, c = st.columns(3)
    trip_distance = a.number_input("Distance (miles)", 0.1, 100.0, float(v["trip_distance"]), key=key("d"))
    fare_amount = b.number_input("Fare ($)", 0.5, 300.0, float(v["fare_amount"]), key=key("f"))
    duration_min = c.number_input("Duration (min)", 1.0, 180.0, float(v["duration_min"]), key=key("t"))
    extra = a.number_input("Extra charges ($)", 0.0, 20.0, float(v["extra"]), key=key("e"))
    tolls_amount = b.number_input("Tolls ($)", 0.0, 100.0, float(v["tolls_amount"]), key=key("l"))
    passenger_count = c.number_input("Passengers", 0, 9, int(v["passenger_count"]), key=key("p"))
    pu = a.number_input("Pickup zone ID", 1, 265, int(v["PULocationID"]), key=key("pu"))
    do = b.number_input("Dropoff zone ID", 1, 265, int(v["DOLocationID"]), key=key("do"))
    rate = c.number_input("Rate type (1 = standard, 2 = JFK)", 1, 6, int(v["RatecodeID"]), key=key("r"))
    hour = a.number_input("Hour of day (0-23)", 0, 23, int(v["hour"]), key=key("h"))
    dow = b.number_input("Day of week (0 = Mon)", 0, 6, int(v["dayofweek"]), key=key("w"))

    if st.button("Estimate tip probability", type="primary"):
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
            base = float(cycles["tip_new"].iloc[-1]) if not cycles.empty else 0.76
            left, right = st.columns([1, 2])
            left.metric("Chance of a 20%+ tip", f"{p:.0%}",
                        f"{(p - base) * 100:+.1f} pts vs a typical trip")
            with right:
                st.progress(min(max(p, 0.0), 1.0))
                st.caption(f"A typical trip in the data gets a 20%+ tip {base:.0%} of the time. "
                           "Because the model has limited skill, most predictions stay "
                           "close to that average.")
            e = httpx.post(f"{API_URL}/explain", json=payload, timeout=10)
            if e.status_code == 200:
                st.subheader("What mattered most")
                f = pd.DataFrame([
                    {"factor": FRIENDLY.get(t["feature"], t["feature"]),
                     "value": t["input_value"], "effect": t["contribution_log_odds"]}
                    for t in e.json()["top_features"]
                ])
                f["direction"] = np.where(f["effect"] > 0, "raises the chance", "lowers the chance")
                for t in f.itertuples():
                    st.write(f"- **{t.factor}** ({t.value:g}) **{t.direction}**")
                st.altair_chart(alt.Chart(f).mark_bar().encode(
                    x=alt.X("effect:Q", title="Push on the prediction (log-odds)"),
                    y=alt.Y("factor:N", sort="-x", title=None),
                    color=alt.Color("direction:N", legend=None,
                                    scale=alt.Scale(domain=["raises the chance", "lowers the chance"],
                                                    range=["#2E9E5B", "#D64545"]))).properties(height=160))
        except httpx.HTTPStatusError as err:
            st.error(f"The service answered {err.response.status_code}: {err.response.text[:300]}")
            st.caption(f"URL called: {err.request.url}. Check that {API_PUBLIC_URL}/docs lists POST /predict.")
        except httpx.HTTPError as err:
            st.error(f"Could not reach the service: {err}. Start it with docker compose or uvicorn.")

# ---------- help ----------
with tab_help:
    st.header("Plain-language glossary")
    terms = {
        "MLOps": "Everything needed to keep a machine-learning model working in real life: "
                 "tracking data and code, retraining, testing, releasing and monitoring.",
        "Cycle": "One round of the loop. A new month of data arrives and the system "
                 "checks, retrains and decides whether to release a new model.",
        "Live model (champion)": "The model currently used to answer predictions.",
        "New model (challenger)": "A candidate trained on the latest data. It replaces the "
                                  "live model only if it scores better on the same test data.",
        "ROC-AUC": "A skill score. 0.5 means no better than guessing, 1.0 means perfect. "
                   "Ours is about 0.6: it has learned something, but not a lot.",
        "Trivial baseline": "A model that always answers the most common outcome. If we "
                            "barely beat it, we should say so.",
        "Drift": "The new data looks different from the data the model learned from, for "
                 "example fares got higher. Models can quietly get worse when this happens.",
        "DVC": "Version control for data, like Git for big files, so every model can be "
               "traced back to the exact data it used.",
        "MLflow": "A logbook for experiments and a registry of model versions.",
        "Docker": "A box that packages the app with everything it needs, so it runs the "
                  "same on any computer.",
    }
    for term, text in terms.items():
        with st.expander(term):
            st.write(text)
    st.caption("Source data: NYC Taxi & Limousine Commission trip records.")