import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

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
NUMERIC_FEATURES = [
    "prior_mi_visits",
    "months_since_prev_visit",
    "past_return_rate",
    "regions_played_before",
    "shows_in_visit",
    "set_length",
    "played_venue_before",
    "log_listeners",
    "plays_per_listener",
]
CATEGORICAL_FEATURES = ["main_region", "season", "top_genre"]
DEFAULT_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
CATEGORICAL_COLS = set(CATEGORICAL_FEATURES)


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
# Model Monitoring Helpers (PSI, Drift, Performance Over Time, Calibration)
# ---------------------------------------------------------------------------
def psi_status(psi_val: float) -> str:
    if pd.isna(psi_val):
        return "N/A"
    if psi_val < 0.10:
        return "🟢 Stable"
    if psi_val < 0.25:
        return "🟡 Moderate"
    return "🔴 Drift"


def compute_numeric_psi(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) for a numeric feature, including missing bucket."""
    eps = 1e-4
    ref_clean = ref.dropna()
    cur_clean = cur.dropna()
    if len(ref_clean) == 0 or len(cur_clean) == 0:
        return np.nan

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(ref_clean, quantiles))
    if len(edges) < 2:
        # Constant feature in reference
        ref_props = [len(ref_clean) / len(ref), ref.isna().mean()]
        cur_props = [len(cur_clean) / len(cur), cur.isna().mean()]
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        ref_counts = np.histogram(ref_clean, bins=edges)[0].astype(float)
        cur_counts = np.histogram(cur_clean, bins=edges)[0].astype(float)

        # Include missing values as an explicit bucket when present
        ref_na = float(ref.isna().sum())
        cur_na = float(cur.isna().sum())
        if ref_na > 0 or cur_na > 0:
            ref_counts = np.append(ref_counts, ref_na)
            cur_counts = np.append(cur_counts, cur_na)

        ref_props = ref_counts / max(len(ref), 1)
        cur_props = cur_counts / max(len(cur), 1)

    ref_p = np.clip(np.asarray(ref_props, dtype=float), eps, None)
    cur_p = np.clip(np.asarray(cur_props, dtype=float), eps, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def compute_categorical_psi(ref: pd.Series, cur: pd.Series) -> float:
    """Compute Population Stability Index (PSI) for a categorical feature."""
    eps = 1e-4
    ref_s = ref.fillna("Missing").astype(str)
    cur_s = cur.fillna("Missing").astype(str)
    categories = sorted(set(ref_s.unique()).union(set(cur_s.unique())))
    ref_dist = ref_s.value_counts(normalize=True)
    cur_dist = cur_s.value_counts(normalize=True)

    psi = 0.0
    for cat in categories:
        rp = max(float(ref_dist.get(cat, 0.0)), eps)
        cp = max(float(cur_dist.get(cat, 0.0)), eps)
        psi += (cp - rp) * math.log(cp / rp)
    return float(psi)


def prepare_features(df: pd.DataFrame, feat_cols: list) -> pd.DataFrame:
    X = df[feat_cols].copy()
    for col in CATEGORICAL_COLS:
        if col in X.columns:
            X[col] = X[col].astype(str)
    return X


@st.cache_data
def compute_monitoring_report(
    visits_df: pd.DataFrame,
    _models: dict,
    _infos: dict,
    target: str,
    ref_split: str,
    cur_split: str,
):
    """Compute feature drift, missingness, prediction drift, yearly performance, and calibration."""
    feats = _infos.get(target, {}).get("features", DEFAULT_FEATURES)
    feats = [f for f in feats if f in visits_df.columns]

    ref_df = visits_df[visits_df["split"] == ref_split].copy()
    cur_df = visits_df[visits_df["split"] == cur_split].copy()

    # For conditional target new_region, filter reference to returned visits if labeled
    if target == "new_region" and ref_split != "live":
        ref_df = ref_df[ref_df["returned_12mo"] == 1].copy()

    # 1. Feature Drift & Missingness Table
    drift_rows = []
    for col in feats:
        is_cat = col in CATEGORICAL_COLS
        psi = (
            compute_categorical_psi(ref_df[col], cur_df[col])
            if is_cat
            else compute_numeric_psi(ref_df[col], cur_df[col])
        )
        ref_miss = float(ref_df[col].isna().mean() * 100)
        cur_miss = float(cur_df[col].isna().mean() * 100)

        if is_cat:
            ref_summary = str(ref_df[col].mode().iloc[0]) if len(ref_df[col].dropna()) else "N/A"
            cur_summary = str(cur_df[col].mode().iloc[0]) if len(cur_df[col].dropna()) else "N/A"
        else:
            ref_med = ref_df[col].median()
            cur_med = cur_df[col].median()
            ref_summary = f"{ref_med:.2f}" if pd.notna(ref_med) else "N/A"
            cur_summary = f"{cur_med:.2f}" if pd.notna(cur_med) else "N/A"

        drift_rows.append(
            {
                "Feature": col,
                "Type": "Categorical" if is_cat else "Numeric",
                "PSI": round(psi, 4) if pd.notna(psi) else np.nan,
                "Status": psi_status(psi),
                f"{ref_split.title()} Median/Mode": ref_summary,
                f"{cur_split.title()} Median/Mode": cur_summary,
                f"{ref_split.title()} Missing %": round(ref_miss, 1),
                f"{cur_split.title()} Missing %": round(cur_miss, 1),
                "Missing Δ (pp)": round(cur_miss - ref_miss, 1),
            }
        )
    drift_df = pd.DataFrame(drift_rows).sort_values("PSI", ascending=False).reset_index(drop=True)

    # 2. Prediction Drift & Out-of-Time Performance
    pred_drift_psi = np.nan
    pred_dist_df = pd.DataFrame()
    yearly_perf_df = pd.DataFrame()
    calib_df = pd.DataFrame()

    pipe = _models.get(target)
    if pipe is not None and len(ref_df) > 0 and len(cur_df) > 0:
        ref_probs = pipe.predict_proba(prepare_features(ref_df, feats))[:, 1]
        cur_probs = pipe.predict_proba(prepare_features(cur_df, feats))[:, 1]
        pred_drift_psi = compute_numeric_psi(pd.Series(ref_probs), pd.Series(cur_probs), bins=10)

        bin_edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0001]
        bin_labels = ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"]
        ref_hist = pd.Series(
            pd.cut(ref_probs, bins=bin_edges, labels=bin_labels, include_lowest=True)
        ).value_counts(normalize=True, sort=False)
        cur_hist = pd.Series(
            pd.cut(cur_probs, bins=bin_edges, labels=bin_labels, include_lowest=True)
        ).value_counts(normalize=True, sort=False)
        pred_dist_df = pd.DataFrame(
            {
                f"{ref_split.title()} (%)": (ref_hist * 100).round(1),
                f"{cur_split.title()} (%)": (cur_hist * 100).round(1),
            }
        )

        # Yearly performance over valid + test labeled rows
        eval_df = visits_df[
            visits_df["split"].isin(["valid", "test"]) & visits_df[target].notna()
        ].copy()
        if len(eval_df) > 0:
            eval_df["year"] = pd.to_datetime(eval_df["start"], errors="coerce").dt.year
            eval_df["prob"] = pipe.predict_proba(prepare_features(eval_df, feats))[:, 1]
            eval_df["y"] = eval_df[target].astype(int)

            y_rows = []
            for yr, grp in eval_df.groupby("year"):
                if pd.isna(yr) or len(grp) < 20:
                    continue
                y_true = grp["y"].values
                prob = grp["prob"].values
                pred = (prob >= 0.5).astype(int)
                has_both = len(np.unique(y_true)) == 2
                y_rows.append(
                    {
                        "Year": str(int(yr)),
                        "Split": str(grp["split"].mode().iloc[0]),
                        "Visits (N)": len(grp),
                        "Actual Yes Rate": round(float(y_true.mean()), 3),
                        "Avg Pred Prob": round(float(prob.mean()), 3),
                        "ROC-AUC": round(float(roc_auc_score(y_true, prob)), 3) if has_both else np.nan,
                        "PR-AUC": round(float(average_precision_score(y_true, prob)), 3) if has_both else np.nan,
                        "F1": round(float(f1_score(y_true, pred, zero_division=0)), 3),
                        "Precision": round(float(precision_score(y_true, pred, zero_division=0)), 3),
                        "Recall": round(float(recall_score(y_true, pred, zero_division=0)), 3),
                        "Brier Score": round(float(brier_score_loss(y_true, prob)), 3),
                    }
                )
            yearly_perf_df = pd.DataFrame(y_rows)

            # Calibration on Test split
            test_eval = eval_df[eval_df["split"] == "test"]
            if len(test_eval) > 0:
                test_eval = test_eval.copy()
                test_eval["bin"] = pd.cut(
                    test_eval["prob"], bins=bin_edges, labels=bin_labels, include_lowest=True
                )
                c_rows = []
                for b_lbl, grp in test_eval.groupby("bin", observed=False):
                    if len(grp) == 0:
                        continue
                    c_rows.append(
                        {
                            "Probability Bin": str(b_lbl),
                            "Avg Predicted (%)": round(float(grp["prob"].mean() * 100), 1),
                            "Actual Yes Rate (%)": round(float(grp["y"].mean() * 100), 1),
                            "Count": len(grp),
                        }
                    )
                calib_df = pd.DataFrame(c_rows)

    return {
        "drift_df": drift_df,
        "pred_drift_psi": pred_drift_psi,
        "pred_dist_df": pred_dist_df,
        "yearly_perf_df": yearly_perf_df,
        "calib_df": calib_df,
        "ref_n": len(ref_df),
        "cur_n": len(cur_df),
        "feats": feats,
    }


# ---------------------------------------------------------------------------
# Load Data & Models
# ---------------------------------------------------------------------------
visits_df, live_df, shows_df = load_data()
models, infos = load_models()
directory = build_artist_directory(visits_df)

# ---------------------------------------------------------------------------
# Top-Level Navigation Tabs
# ---------------------------------------------------------------------------
tab_app, tab_monitor = st.tabs(["🎸 Comeback Predictor", "📈 Model Monitoring"])

# ===========================================================================
# TAB 1: Comeback Predictor (Original Single-Page Experience)
# ===========================================================================
with tab_app:
    # 1. Header & Artist Search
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
        selected_label = st.selectbox(
            "Select an artist", options=labels, index=default_idx, key="artist_select"
        )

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

    # 2. Instant Prediction Result (Above the Fold)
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
            st.metric(
                "Return in 12 Months",
                fmt_pct(p_ret),
                delta=likelihood_tag(p_ret),
                delta_color="off",
            )
            if pd.notna(p_ret):
                st.progress(min(max(p_ret, 0.0), 1.0))
        with c2:
            st.metric(
                "New MI Region (if returning)",
                fmt_pct(p_reg),
                delta=likelihood_tag(p_reg),
                delta_color="off",
            )
            if pd.notna(p_reg):
                st.progress(min(max(p_reg, 0.0), 1.0))
        with c3:
            st.metric(
                "Last Visit",
                str(live_row["start"]),
                delta=f"{live_row['cities']} ({live_row['main_region']})",
                delta_color="off",
            )
    else:
        hist_rate = artist_visits["returned_12mo"].dropna().mean()
        c1, c2, c3 = st.columns(3)
        c1.metric("Live Prediction", "Outside 12m Window")
        c2.metric("Historical Return Rate", fmt_pct(hist_rate))
        c3.metric(
            "Last Visit",
            str(latest["start"]),
            delta=f"{latest['cities']} ({latest['main_region']})",
            delta_color="off",
        )

    # Visual split: History Table + Michigan Map
    left_col, right_col = st.columns([1.6, 1.0], gap="medium")

    with left_col:
        st.markdown("##### Michigan Visit History")
        cols = [
            c
            for c in ["start", "cities", "main_region", "shows_in_visit", "returned_12mo", "new_region"]
            if c in artist_visits.columns
        ]
        hist_table = artist_visits[cols].copy()
        if "returned_12mo" in hist_table.columns:
            hist_table["returned_12mo"] = (
                hist_table["returned_12mo"].map({1.0: "✅ Yes", 0.0: "❌ No"}).fillna("⏳ Live")
            )
        if "new_region" in hist_table.columns:
            hist_table["new_region"] = (
                hist_table["new_region"].map({1.0: "✅ Yes", 0.0: "Same"}).fillna("—")
            )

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

    # 3. Live Comeback Leaderboard (Compact)
    st.divider()
    st.markdown("### 📡 Top Predicted Comebacks (Next 12 Months)")

    f1, f2, f3 = st.columns([1.0, 1.2, 1.2])
    with f1:
        exclude_local = st.toggle("Exclude MI local acts", value=True, key="radar_exclude_local")
    with f2:
        region_choice = st.selectbox(
            "Region",
            ["All Regions"] + sorted(live_df["main_region"].dropna().unique().tolist()),
            key="radar_region",
        )
    with f3:
        genre_choice = st.selectbox(
            "Genre",
            ["All Genres"] + sorted(live_df["top_genre"].dropna().unique().tolist()),
            key="radar_genre",
        )

    radar = live_df.copy()
    if exclude_local:
        radar = radar[radar["is_local"] == 0]
    if region_choice != "All Regions":
        radar = radar[radar["main_region"] == region_choice]
    if genre_choice != "All Genres":
        radar = radar[radar["top_genre"] == genre_choice]
    if "prob_returned_12mo" in radar.columns:
        radar = radar.sort_values("prob_returned_12mo", ascending=False)

    radar_cols = [
        c
        for c in [
            "artist_name",
            "start",
            "cities",
            "main_region",
            "top_genre",
            "prob_returned_12mo",
            "prob_new_region",
        ]
        if c in radar.columns
    ]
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
            "prob_returned_12mo": st.column_config.ProgressColumn(
                "Return Prob", min_value=0, max_value=100, format="%.0f%%"
            ),
            "prob_new_region": st.column_config.ProgressColumn(
                "New Region Prob", min_value=0, max_value=100, format="%.0f%%"
            ),
        },
    )

    # 4. Optional Collapsible Extras
    exp1, exp2 = st.columns(2)

    with exp1:
        with st.expander("🎛️ Try a Custom Scenario (What-If Simulator)"):
            if "returned_12mo" not in models or "new_region" not in models:
                st.caption("Model `.joblib` files not found in `models/`.")
            else:
                with st.form("quick_sim"):
                    s1, s2, s3 = st.columns(3)
                    with s1:
                        prior_visits = st.number_input("Prior Visits", 0, 50, 2, key="sim_prior")
                        months_prev = st.number_input(
                            "Months Since Last", 1.0, 120.0, 12.0, step=1.0, key="sim_months"
                        )
                        past_rate = st.slider(
                            "Past Return Rate", 0.0, 1.0, 0.5, step=0.1, key="sim_rate"
                        )
                        regions_before = st.number_input(
                            "Prior Regions", 0, 6, 1, key="sim_regions"
                        )
                    with s2:
                        main_region = st.selectbox("Region", REGIONS, key="sim_region")
                        season = st.selectbox("Season", SEASONS, index=2, key="sim_season")
                        top_genre = st.selectbox("Genre", GENRES, key="sim_genre")
                        shows_in_visit = st.number_input(
                            "Shows in Visit", 1, 10, 1, key="sim_shows"
                        )
                    with s3:
                        set_length = st.number_input("Songs / Show", 5, 45, 18, key="sim_songs")
                        played_venue = st.checkbox(
                            "Played Venue Before", value=False, key="sim_venue"
                        )
                        listeners = st.number_input(
                            "Last.fm Listeners", 0, 20_000_000, 500_000, step=100_000, key="sim_list"
                        )
                        ppl = st.number_input(
                            "Plays / Listener", 0.0, 500.0, 50.0, step=10.0, key="sim_ppl"
                        )

                    run_sim = st.form_submit_button(
                        "Predict", type="primary", use_container_width=True
                    )

                if run_sim:
                    first = prior_visits == 0
                    row_data = {
                        "prior_mi_visits": int(prior_visits),
                        "months_since_prev_visit": np.nan if first else float(months_prev),
                        "past_return_rate": np.nan if first else float(past_rate),
                        "regions_played_before": 0
                        if first
                        else int(min(regions_before, prior_visits)),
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
                    rows.append(
                        {
                            "Target": label,
                            "Model": info.get("model", "N/A"),
                            "ROC-AUC": tm.get("roc_auc"),
                            "PR-AUC": tm.get("pr_auc"),
                            "F1": tm.get("f1_yes"),
                        }
                    )
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                st.caption("Sources: Setlist.fm & Last.fm (current listener counts).")
            else:
                st.caption("Model info JSON files not found.")

# ===========================================================================
# TAB 2: Model Monitoring Dashboard
# ===========================================================================
with tab_monitor:
    m_hdr, m_ctrl1, m_ctrl2 = st.columns([1.8, 1.0, 1.0], vertical_alignment="bottom")
    with m_hdr:
        st.title("📈 Model Monitoring Dashboard")
        st.caption(
            "Track out-of-time performance decay, prediction drift, feature PSI, and missing-data health."
        )
    with m_ctrl1:
        mon_target = st.selectbox(
            "Target Model",
            options=["returned_12mo", "new_region"],
            format_func=lambda t: (
                "Target A · Return in 12 Months"
                if t == "returned_12mo"
                else "Target B · New Region (Conditional)"
            ),
            key="mon_target",
        )
    with m_ctrl2:
        compare_mode = st.selectbox(
            "Drift Comparison",
            options=[("train", "live"), ("train", "test"), ("test", "live")],
            format_func=lambda p: f"{p[0].title()} (Ref) → {p[1].title()} (Current)",
            key="mon_compare",
        )

    ref_split, cur_split = compare_mode
    report = compute_monitoring_report(visits_df, models, infos, mon_target, ref_split, cur_split)

    drift_df = report["drift_df"]
    pred_psi = report["pred_drift_psi"]
    pred_dist_df = report["pred_dist_df"]
    yearly_perf_df = report["yearly_perf_df"]
    calib_df = report["calib_df"]

    target_info = infos.get(mon_target, {})
    test_metrics = target_info.get("test_metrics", {})
    model_family = str(target_info.get("model", "N/A")).upper()

    n_drift = int((drift_df["PSI"] >= 0.25).sum()) if len(drift_df) else 0
    n_moderate = int(((drift_df["PSI"] >= 0.10) & (drift_df["PSI"] < 0.25)).sum()) if len(drift_df) else 0
    max_miss_delta = float(drift_df["Missing Δ (pp)"].abs().max()) if len(drift_df) else 0.0

    # --- Top Health KPI Strip ---
    st.divider()
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Active Model", model_family, delta=mon_target, delta_color="off")
    k2.metric(
        "Test ROC-AUC",
        f"{test_metrics.get('roc_auc', 0):.3f}" if test_metrics.get("roc_auc") is not None else "N/A",
        delta=f"PR-AUC {test_metrics.get('pr_auc', 0):.3f}" if test_metrics.get("pr_auc") is not None else None,
        delta_color="off",
    )
    k3.metric(
        "Prediction Drift (PSI)",
        f"{pred_psi:.3f}" if pd.notna(pred_psi) else "N/A",
        delta=psi_status(pred_psi),
        delta_color="off",
    )
    k4.metric(
        "Drifted Features (PSI ≥ 0.25)",
        f"{n_drift} / {len(drift_df)}",
        delta=f"{n_moderate} moderate (0.10–0.25)",
        delta_color="off",
    )
    k5.metric(
        "Sample Volume",
        f"{report['cur_n']:,}",
        delta=f"vs. {report['ref_n']:,} in {ref_split}",
        delta_color="off",
    )

    # Alert Banner
    latest_auc = (
        float(yearly_perf_df["ROC-AUC"].dropna().iloc[-1])
        if len(yearly_perf_df) > 0 and yearly_perf_df["ROC-AUC"].notna().any()
        else None
    )
    alerts = []
    if pd.notna(pred_psi) and pred_psi >= 0.25:
        alerts.append(f"Prediction score PSI is **{pred_psi:.3f}** (≥ 0.25 threshold).")
    if n_drift > 0:
        drifted_names = ", ".join(drift_df.loc[drift_df["PSI"] >= 0.25, "Feature"].tolist()[:4])
        alerts.append(f"**{n_drift} feature(s)** exceed PSI ≥ 0.25 ({drifted_names}).")
    if latest_auc is not None and latest_auc < 0.70:
        alerts.append(f"Latest annual ROC-AUC dipped to **{latest_auc:.3f}** (< 0.70 threshold).")
    if max_miss_delta >= 10.0:
        alerts.append(f"Missingness shifted by up to **{max_miss_delta:.1f} pp** between splits.")

    if alerts:
        st.warning("**Monitoring Alerts:** " + " · ".join(alerts))
    else:
        st.success(
            "**System Healthy:** Prediction drift, feature stability, and out-of-time ROC-AUC are within acceptable thresholds."
        )

    # --- Section 1: Performance Over Time & Calibration ---
    st.markdown("### 1. Out-of-Time Performance & Calibration")
    p_left, p_right = st.columns([1.35, 1.0], gap="medium")

    with p_left:
        st.markdown("##### Annual Model Performance (Valid 2022 & Test 2023+)")
        if len(yearly_perf_df) > 0:
            chart_df = yearly_perf_df.set_index("Year")[["ROC-AUC", "PR-AUC", "F1"]]
            st.line_chart(chart_df, height=250)
            st.dataframe(
                yearly_perf_df[
                    ["Year", "Split", "Visits (N)", "Actual Yes Rate", "ROC-AUC", "PR-AUC", "F1", "Brier Score"]
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Saved `.joblib` model or labeled out-of-time rows unavailable.")

    with p_right:
        st.markdown("##### Test Calibration (Predicted vs. Actual %)")
        if len(calib_df) > 0:
            st.bar_chart(
                calib_df.set_index("Probability Bin")[["Avg Predicted (%)", "Actual Yes Rate (%)"]],
                height=250,
            )
            st.dataframe(calib_df, use_container_width=True, hide_index=True)
        else:
            st.info("Calibration summary unavailable.")

    # --- Section 2: Prediction & Feature Drift ---
    st.divider()
    st.markdown(f"### 2. Data & Prediction Drift (`{ref_split}` → `{cur_split}`)")

    d_left, d_right = st.columns([1.45, 1.0], gap="medium")

    with d_left:
        st.markdown("##### Feature Stability & Missingness Table (Sorted by PSI)")
        st.dataframe(
            drift_df,
            use_container_width=True,
            hide_index=True,
            height=360,
            column_config={
                "PSI": st.column_config.NumberColumn("PSI", format="%.3f"),
                f"{ref_split.title()} Missing %": st.column_config.NumberColumn(format="%.1f%%"),
                f"{cur_split.title()} Missing %": st.column_config.NumberColumn(format="%.1f%%"),
                "Missing Δ (pp)": st.column_config.NumberColumn("Missing Δ (pp)", format="%+.1f"),
            },
        )
        st.caption("PSI thresholds: < 0.10 Stable · 0.10–0.25 Moderate Shift · ≥ 0.25 Significant Drift")

    with d_right:
        st.markdown("##### Prediction Score Distribution Shift")
        if len(pred_dist_df) > 0:
            st.bar_chart(pred_dist_df, height=210)
        else:
            st.caption("Prediction distribution unavailable.")

        # Interactive single-feature drill-down
        st.markdown("##### Inspect Feature Distribution")
        inspect_feat = st.selectbox(
            "Select a feature to inspect",
            options=drift_df["Feature"].tolist(),
            key="mon_inspect_feat",
        )
        ref_s = visits_df.loc[visits_df["split"] == ref_split, inspect_feat]
        cur_s = visits_df.loc[visits_df["split"] == cur_split, inspect_feat]

        if inspect_feat in CATEGORICAL_COLS:
            r_vc = ref_s.fillna("Missing").astype(str).value_counts(normalize=True) * 100
            c_vc = cur_s.fillna("Missing").astype(str).value_counts(normalize=True) * 100
            comp_df = pd.DataFrame(
                {f"{ref_split.title()} (%)": r_vc, f"{cur_split.title()} (%)": c_vc}
            ).fillna(0.0).round(1)
            st.bar_chart(comp_df, height=180)
        else:
            ref_clean = ref_s.dropna()
            cur_clean = cur_s.dropna()
            if len(ref_clean) > 0 and len(cur_clean) > 0:
                edges = np.unique(np.quantile(ref_clean, np.linspace(0, 1, 6)))
                if len(edges) >= 2:
                    edges[0] = min(float(ref_clean.min()), float(cur_clean.min())) - 1e-6
                    edges[-1] = max(float(ref_clean.max()), float(cur_clean.max())) + 1e-6
                    r_bin = pd.cut(ref_clean, bins=edges, include_lowest=True).value_counts(
                        normalize=True, sort=False
                    ) * 100
                    c_bin = pd.cut(cur_clean, bins=edges, include_lowest=True).value_counts(
                        normalize=True, sort=False
                    ) * 100
                    comp_df = pd.DataFrame(
                        {
                            f"{ref_split.title()} (%)": r_bin.values,
                            f"{cur_split.title()} (%)": c_bin.values,
                        },
                        index=[str(idx) for idx in r_bin.index],
                    ).round(1)
                    st.bar_chart(comp_df, height=180)
                else:
                    st.caption("Feature has constant values in reference split.")

    # --- Section 3: Retraining Triggers & MLOps Notes ---
    st.divider()
    with st.expander("🛠️ Monitoring Policy & Retraining Triggers"):
        st.markdown(
            """
            * **Performance Trigger:** Retrain if annual out-of-time **ROC-AUC drops below 0.70** or **Brier Score increases by > 0.03**.
            * **Drift Trigger:** Investigate or retrain if **Prediction PSI ≥ 0.25** or **≥ 3 top features** show PSI ≥ 0.25.
            * **Data Quality Trigger:** Flag upstream Setlist.fm / Last.fm API issues if missingness spikes by **> 10 percentage points** (e.g., `set_length` or `log_listeners`).
            * **Known Leakage Watch:** `log_listeners` and `plays_per_listener` are static Last.fm snapshots; monitor their drift carefully when adding newly discovered artists.
            """
        )
