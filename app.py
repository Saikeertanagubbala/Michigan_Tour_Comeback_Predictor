import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page Setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Michigan Comeback Predictor",
    page_icon="🎸",
    layout="wide",
)

DATA_DIR = Path("data")
MODELS_DIR = Path("models")

REGIONS = [
    "Metro Detroit",
    "West MI & Grand Rapids",
    "Ann Arbor",
    "Lansing",
    "Northern MI",
    "Other MI",
]
SEASONS = ["winter", "spring", "summer", "fall"]
GENRES = [
    "indie/alt",
    "rock",
    "pop",
    "metal/hardcore",
    "punk/emo",
    "country/folk",
    "hip-hop/rap",
    "r&b/soul",
    "electronic",
    "jazz/blues",
    "other/unknown",
]
DEFAULT_FEATURES = [
    "prior_mi_visits",
    "months_since_prev_visit",
    "past_return_rate",
    "regions_played_before",
    "shows_in_visit",
    "set_length",
    "played_venue_before",
    "log_listeners",
    "plays_per_listener",
    "main_region",
    "season",
    "top_genre",
]
CATEGORICAL_COLS = {"main_region", "season", "top_genre"}


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    visits_path = DATA_DIR / "visits.csv"
    live_path = DATA_DIR / "live_predictions.csv"
    shows_path = DATA_DIR / "shows.csv"

    if not visits_path.exists() or not live_path.exists():
        st.error("Missing `data/visits.csv` or `data/live_predictions.csv`.")
        st.stop()

    visits_df = pd.read_csv(visits_path)
    live_df = pd.read_csv(live_path)
    shows_df = pd.read_csv(shows_path) if shows_path.exists() else None

    # Attach genre, local flag, and artist_key from visits.csv to live predictions
    join_keys = ["artist_name", "start", "end", "main_region"]
    extra_cols = ["artist_key", "is_local", "top_genre", "prior_mi_visits"]
    missing = [c for c in extra_cols if c not in live_df.columns and c in visits_df.columns]
    if missing:
        meta = (
            visits_df[visits_df["split"] == "live"][join_keys + missing]
            .drop_duplicates(subset=join_keys)
        )
        live_df = live_df.merge(meta, on=join_keys, how="left")

    live_df["is_local"] = live_df.get("is_local", 0)
    live_df["is_local"] = live_df["is_local"].fillna(0).astype(int)
    live_df["top_genre"] = live_df.get("top_genre", "other/unknown")
    live_df["top_genre"] = live_df["top_genre"].fillna("other/unknown").astype(str)

    return visits_df, live_df, shows_df


@st.cache_resource
def load_models():
    models, infos = {}, {}
    for target in ["returned_12mo", "new_region"]:
        m_path = MODELS_DIR / f"{target}.joblib"
        i_path = MODELS_DIR / f"{target}_info.json"
        if m_path.exists():
            models[target] = joblib.load(m_path)
        if i_path.exists():
            with open(i_path, "r", encoding="utf-8") as f:
                infos[target] = json.load(f)
    return models, infos


@st.cache_data
def build_artist_directory(visits_df: pd.DataFrame):
    summary = (
        visits_df.groupby(["artist_key", "artist_name"], as_index=False)
        .agg(
            total_visits=("visit_num", "count"),
            last_visit=("start", "max"),
            has_live=("split", lambda s: int((s == "live").any())),
        )
    )
    name_counts = summary["artist_name"].value_counts()

    def make_label(row):
        if name_counts[row["artist_name"]] > 1:
            return f"{row['artist_name']} ({row['total_visits']} visits)"
        return row["artist_name"]

    summary["label"] = summary.apply(make_label, axis=1)
    return summary.sort_values(
        by=["has_live", "total_visits", "artist_name"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def fmt_pct(val):
    return "N/A" if pd.isna(val) else f"{val * 100:.0f}%"


def likelihood_tag(prob):
    if pd.isna(prob):
        return ""
    if prob >= 0.65:
        return "High"
    if prob >= 0.35:
        return "Moderate"
    return "Low"


# ---------------------------------------------------------------------------
# Load Data & Models
# ---------------------------------------------------------------------------
visits_df, live_df, shows_df = load_data()
models, infos = load_models()
directory = build_artist_directory(visits_df)

# ---------------------------------------------------------------------------
# 1. Header & Artist Search
# ---------------------------------------------------------------------------
title_col, search_col = st.columns([1.4, 1.0], vertical_alignment="bottom")

with title_col:
    st.title("🎸 Michigan Comeback Predictor")
    st.caption("Will an artist return to Michigan within 12 months — and play a new region?")

with search_col:
    labels = directory["label"].tolist()
    default_idx = 0
    for name in ["The Neighbourhood", "Wallows", "The Weeknd"]:
        if name in labels:
            default_idx = labels.index(name)
            break
    selected_label = st.selectbox("Select an artist", options=labels, index=default_idx)

selected = directory.loc[directory["label"] == selected_label].iloc[0]
artist_key = selected["artist_key"]
artist_name = selected["artist_name"]

artist_visits = (
    visits_df[visits_df["artist_key"] == artist_key]
    .sort_values("start", ascending=False)
    .reset_index(drop=True)
)
latest = artist_visits.iloc[0]

if "artist_key" in live_df.columns:
    artist_live = live_df[live_df["artist_key"] == artist_key]
else:
    artist_live = live_df[live_df["artist_name"] == artist_name]

# ---------------------------------------------------------------------------
# 2. Instant Prediction Result (Above the Fold)
# ---------------------------------------------------------------------------
st.divider()

is_local = int(latest.get("is_local", 0))
tag_text = "🏠 MI Local" if is_local == 1 else "🚐 Touring Act"
genre_text = str(latest.get("top_genre", "other/unknown"))

st.markdown(f"### {artist_name}  `{genre_text}`  `{tag_text}`")

if len(artist_live) > 0:
    live_row = artist_live.sort_values("start", ascending=False).iloc[0]
    p_ret = float(live_row.get("prob_returned_12mo", np.nan))
    p_reg = float(live_row.get("prob_new_region", np.nan))

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Return in 12 Months", fmt_pct(p_ret), delta=likelihood_tag(p_ret), delta_color="off")
        if pd.notna(p_ret):
            st.progress(min(max(p_ret, 0.0), 1.0))
    with c2:
        st.metric("New MI Region (if returning)", fmt_pct(p_reg), delta=likelihood_tag(p_reg), delta_color="off")
        if pd.notna(p_reg):
            st.progress(min(max(p_reg, 0.0), 1.0))
    with c3:
        st.metric("Last Visit", str(live_row["start"]), delta=f"{live_row['cities']} ({live_row['main_region']})", delta_color="off")
else:
    hist_rate = artist_visits["returned_12mo"].dropna().mean()
    c1, c2, c3 = st.columns(3)
    c1.metric("Live Prediction", "Outside 12m Window")
    c2.metric("Historical Return Rate", fmt_pct(hist_rate))
    c3.metric("Last Visit", str(latest["start"]), delta=f"{latest['cities']} ({latest['main_region']})", delta_color="off")

# Visual split: History Table + Michigan Map
left_col, right_col = st.columns([1.6, 1.0], gap="medium")

with left_col:
    st.markdown("##### Michigan Visit History")
    cols = [c for c in ["start", "cities", "main_region", "shows_in_visit", "returned_12mo", "new_region"] if c in artist_visits.columns]
    hist_table = artist_visits[cols].copy()
    if "returned_12mo" in hist_table.columns:
        hist_table["returned_12mo"] = hist_table["returned_12mo"].map({1.0: "✅ Yes", 0.0: "❌ No"}).fillna("⏳ Live")
    if "new_region" in hist_table.columns:
        hist_table["new_region"] = hist_table["new_region"].map({1.0: "✅ Yes", 0.0: "Same"}).fillna("—")

    st.dataframe(
        hist_table,
        use_container_width=True,
        hide_index=True,
        height=240,
        column_config={
            "start": "Date",
            "cities": "Cities",
            "main_region": "Region",
            "shows_in_visit": st.column_config.NumberColumn("Shows", format="%d"),
            "returned_12mo": "Returned?",
            "new_region": "New Region?",
        },
    )

with right_col:
    st.markdown("##### Michigan Show Map")
    if shows_df is not None and {"artist_key", "lat", "lon"}.issubset(shows_df.columns):
        artist_shows = shows_df[shows_df["artist_key"] == artist_key].dropna(subset=["lat", "lon"])
        if len(artist_shows) > 0:
            st.map(artist_shows[["lat", "lon"]], zoom=5, height=240)
        else:
            st.caption("No coordinates available.")
    else:
        st.caption("Map unavailable.")

# ---------------------------------------------------------------------------
# 3. Live Comeback Leaderboard (Compact)
# ---------------------------------------------------------------------------
st.divider()
st.markdown("### 📡 Top Predicted Comebacks (Next 12 Months)")

f1, f2, f3 = st.columns([1.0, 1.2, 1.2])
with f1:
    exclude_local = st.toggle("Exclude MI local acts", value=True)
with f2:
    region_choice = st.selectbox("Region", ["All Regions"] + sorted(live_df["main_region"].dropna().unique().tolist()))
with f3:
    genre_choice = st.selectbox("Genre", ["All Genres"] + sorted(live_df["top_genre"].dropna().unique().tolist()))

radar = live_df.copy()
if exclude_local:
    radar = radar[radar["is_local"] == 0]
if region_choice != "All Regions":
    radar = radar[radar["main_region"] == region_choice]
if genre_choice != "All Genres":
    radar = radar[radar["top_genre"] == genre_choice]
if "prob_returned_12mo" in radar.columns:
    radar = radar.sort_values("prob_returned_12mo", ascending=False)

radar_cols = [c for c in ["artist_name", "start", "cities", "main_region", "top_genre", "prob_returned_12mo", "prob_new_region"] if c in radar.columns]
radar_display = radar[radar_cols].head(50).copy()
for pcol in ["prob_returned_12mo", "prob_new_region"]:
    if pcol in radar_display.columns:
        radar_display[pcol] = (radar_display[pcol] * 100.0).round(1)

st.dataframe(
    radar_display,
    use_container_width=True,
    hide_index=True,
    height=320,
    column_config={
        "artist_name": "Artist",
        "start": "Last Visit",
        "cities": "Cities",
        "main_region": "Region",
        "top_genre": "Genre",
        "prob_returned_12mo": st.column_config.ProgressColumn("Return Prob", min_value=0, max_value=100, format="%.0f%%"),
        "prob_new_region": st.column_config.ProgressColumn("New Region Prob", min_value=0, max_value=100, format="%.0f%%"),
    },
)

# ---------------------------------------------------------------------------
# 4. Optional Collapsible Extras (Clean for Slides, Handy for Q&A)
# ---------------------------------------------------------------------------
exp1, exp2 = st.columns(2)

with exp1:
    with st.expander("🎛️ Try a Custom Scenario (What-If Simulator)"):
        if "returned_12mo" not in models or "new_region" not in models:
            st.caption("Model `.joblib` files not found in `models/`.")
        else:
            with st.form("quick_sim"):
                s1, s2, s3 = st.columns(3)
                with s1:
                    prior_visits = st.number_input("Prior Visits", 0, 50, 2)
                    months_prev = st.number_input("Months Since Last", 1.0, 120.0, 12.0, step=1.0)
                    past_rate = st.slider("Past Return Rate", 0.0, 1.0, 0.5, step=0.1)
                    regions_before = st.number_input("Prior Regions", 0, 6, 1)
                with s2:
                    main_region = st.selectbox("Region", REGIONS)
                    season = st.selectbox("Season", SEASONS, index=2)
                    top_genre = st.selectbox("Genre", GENRES)
                    shows_in_visit = st.number_input("Shows in Visit", 1, 10, 1)
                with s3:
                    set_length = st.number_input("Songs / Show", 5, 45, 18)
                    played_venue = st.checkbox("Played Venue Before", value=False)
                    listeners = st.number_input("Last.fm Listeners", 0, 20_000_000, 500_000, step=100_000)
                    ppl = st.number_input("Plays / Listener", 0.0, 500.0, 50.0, step=10.0)

                run_sim = st.form_submit_button("Predict", type="primary", use_container_width=True)

            if run_sim:
                first = prior_visits == 0
                row_data = {
                    "prior_mi_visits": int(prior_visits),
                    "months_since_prev_visit": np.nan if first else float(months_prev),
                    "past_return_rate": np.nan if first else float(past_rate),
                    "regions_played_before": 0 if first else int(min(regions_before, prior_visits)),
                    "shows_in_visit": int(shows_in_visit),
                    "set_length": float(set_length),
                    "played_venue_before": int(played_venue),
                    "log_listeners": round(math.log1p(listeners), 2) if listeners > 0 else np.nan,
                    "plays_per_listener": float(ppl) if listeners > 0 and ppl > 0 else np.nan,
                    "main_region": str(main_region),
                    "season": str(season),
                    "top_genre": str(top_genre),
                }
                ret_feats = infos.get("returned_12mo", {}).get("features", DEFAULT_FEATURES)
                reg_feats = infos.get("new_region", {}).get("features", DEFAULT_FEATURES)
                X_ret = pd.DataFrame([{k: row_data.get(k, np.nan) for k in ret_feats}])
                X_reg = pd.DataFrame([{k: row_data.get(k, np.nan) for k in reg_feats}])
                for col in CATEGORICAL_COLS:
                    if col in X_ret.columns:
                        X_ret[col] = X_ret[col].astype(str)
                    if col in X_reg.columns:
                        X_reg[col] = X_reg[col].astype(str)

                pr = float(models["returned_12mo"].predict_proba(X_ret)[0, 1])
                pg = float(models["new_region"].predict_proba(X_reg)[0, 1])
                o1, o2 = st.columns(2)
                o1.metric("Return in 12 Months", fmt_pct(pr))
                o2.metric("New Region", fmt_pct(pg))

with exp2:
    with st.expander("📊 Model Test Metrics (2023+ Split)"):
        rows = []
        for key, label in [("returned_12mo", "Return (12m)"), ("new_region", "New Region")]:
            info = infos.get(key)
            if info:
                tm = info.get("test_metrics", {})
                rows.append({
                    "Target": label,
                    "Model": info.get("model", "N/A"),
                    "ROC-AUC": tm.get("roc_auc"),
                    "PR-AUC": tm.get("pr_auc"),
                    "F1": tm.get("f1_yes"),
                })
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.caption("Sources: Setlist.fm & Last.fm (current listener counts).")
        else:
            st.caption("Model info JSON files not found.")
