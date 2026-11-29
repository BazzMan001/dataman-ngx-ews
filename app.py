import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="NGX Early Warning System (EWS)",
    layout="wide",
    initial_sidebar_state="expanded",
)


REQUIRED_T2_FEATURES = [
    "Lagged_NSE_ASI_Return",
    "Lagged_Log_Volume",
    "Lagged_Inflation",
    "Lagged_M2_Growth",
    "Lagged_FX_Vola",
    "Lagged_FX_Trend",
    "Lagged_Oil_Vola",
    "Lagged_Oil_Fluct",
    "Lagged_Stand_Vola_Index",
]

DATE_CANDIDATES = ["Target_Month", "Date", "Month", "Period", "target_month", "date"]


def validate_and_prepare_t2_csv(uploaded_file) -> tuple[pd.DataFrame, str | None]:
    """
    Validates an uploaded t-2 CSV for schema completeness, numeric coercion,
    date sorting, and missing/infinite values.
    Returns (prepared_df, date_col_used). Calls st.stop() on invalid inputs.
    """
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read the uploaded CSV file: {exc}")
        st.stop()

    if df.empty:
        st.error("The uploaded CSV is empty. Please upload a file containing monthly t-2 rows.")
        st.stop()

    # 1. Check required 9 lagged predictors
    missing_cols = [c for c in REQUIRED_T2_FEATURES if c not in df.columns]
    if missing_cols:
        st.error(
            "Uploaded CSV is missing required t-2 predictor columns: "
            + ", ".join(missing_cols)
        )
        st.stop()

    # 2. Coerce predictor columns to numeric
    for col in REQUIRED_T2_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 3. Check for NaNs or infinities in predictors
    bad_mask = df[REQUIRED_T2_FEATURES].isna() | np.isinf(df[REQUIRED_T2_FEATURES].to_numpy())
    if bad_mask.to_numpy().any():
        bad_rows = df.index[bad_mask.any(axis=1)].tolist()[:10]
        bad_cols = [c for c in REQUIRED_T2_FEATURES if df[c].isna().any() or np.isinf(df[c]).any()]
        st.error(
            f"Missing or non-numeric values detected in columns {bad_cols} "
            f"(sample row indices: {bad_rows}). Clean or interpolate missing values before scoring."
        )
        st.stop()

    # 4. Detect & parse date column if present, then sort chronologically
    date_col = next((c for c in DATE_CANDIDATES if c in df.columns), None)
    if date_col is not None:
        parsed_dates = pd.to_datetime(df[date_col], errors="coerce")
        if parsed_dates.isna().any():
            st.warning(
                f"Some values in '{date_col}' could not be parsed as dates; "
                "rows will remain in their uploaded order."
            )
        else:
            df["_parsed_date"] = parsed_dates
            df = df.sort_values("_parsed_date").reset_index(drop=True)
            df[date_col] = df["_parsed_date"]
            df = df.drop(columns=["_parsed_date"])

    return df, date_col
 # Load baseline 2008-2024 dataset & trained model
df_default = pd.read_csv("data/ngx_t2_features.csv")
model = joblib.load("models/ngx_rf_model.joblib")   

# --- 1. Model & Config Registry (Supports Instant Multi-Exchange Switching) ---
MARKET_PROFILES = {
    "NGX (Nigerian Exchange)": {
        "model_path": "models/ngx_rf_model.joblib",
        "data_path": "data/ngx_t2_features.csv",
        "default_tau": 0.35,
        "balanced_acc": 0.6000,
        "regulator": "SEC Nigeria / Central Bank of Nigeria (CBN)",
        "features": [
            "Lagged_Stand_Vola_Index",
            "Lagged_Log_Volume",
            "Lagged_NSE_ASI_Return",
            "Lagged_Oil_Vola",
            "Lagged_Oil_Fluct",
            "Lagged_FX_Vola",
            "Lagged_FX_Trend",
            "Lagged_M2_Growth",
            "Lagged_Inflation",
        ],
    },
    # Drop in JSE or RSE artifacts here without changing UI code
}


@st.cache_resource
def load_model(model_path: str):
    """Cache serialized Balanced Random Forest in memory."""
    return joblib.load(model_path)



@st.cache_data(ttl=3600)
def load_t2_data(data_path: str) -> pd.DataFrame:
    """Cache validated t-2 lagged feature matrix."""
    df = pd.read_csv(data_path)

    candidate_date_cols = [
        "Target_Month",
        "Date",
        "Month",
        "Period",
        "Observation_Date",
        "Year_Month",
    ]
    date_col = next((c for c in candidate_date_cols if c in df.columns), None)

    if date_col is not None:
        df["Target_Month"] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=["Target_Month"]).sort_values("Target_Month").reset_index(drop=True)
    else:
        # Fallback if the CSV only has feature rows without an explicit date column
        df["Target_Month"] = pd.date_range(start="2000-01-01", periods=len(df), freq="MS")

    return df
@st.cache_data(ttl=300)
def load_scored_series(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["Target_Month"])
    return df.sort_values("Target_Month").reset_index(drop=True)


def load_run_status(status_path: str) -> dict | None:
    p = Path(status_path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


# --- 2. Sidebar Controls ---
st.sidebar.header("EWS Surveillance Controls")
selected_market = st.sidebar.selectbox(
    "Active Market Model", list(MARKET_PROFILES.keys())
)
profile = MARKET_PROFILES[selected_market]

tau = st.sidebar.slider(
    "Operational Alert Cutoff (τ*)",
    min_value=0.10,
    max_value=0.70,
    value=float(profile["default_tau"]),
    step=0.01,
    help="Calibrated default τ* = 0.35 optimizes rare-event F1 balance.",
)

uploaded_csv = st.sidebar.file_uploader(
    "Optional: Upload Updated t-2 Monthly CSV",
    type=["csv"],
    help="Provide a CSV with the 9 t-2 lagged predictors and an optional Target_Month/Date column.",
)

if uploaded_csv is not None:
    df_active, date_col = validate_and_prepare_t2_csv(uploaded_csv)
    st.sidebar.success(f"Custom upload active: {len(df_active)} rows validated.")
    st.info(
        "**Custom Dataset Mode:** Displaying predictions for your uploaded CSV rather than the "
        "default `2008–2024` NGX baseline. Treat outputs as diagnostic decision support."
    )
else:
    df_active = df_default.copy()
    date_col = "Target_Month" if "Target_Month" in df_active.columns else None

# --- 3. Load Artifacts & Score ---
def parse_t2_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    candidate_date_cols = [
        "Target_Month",
        "Date",
        "Month",
        "Period",
        "Observation_Date",
        "Year_Month",
    ]
    date_col = next((c for c in candidate_date_cols if c in df.columns), None)

    if date_col is not None:
        df["Target_Month"] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=["Target_Month"]).sort_values("Target_Month").reset_index(drop=True)
    else:
        df["Target_Month"] = pd.date_range(start="2000-01-01", periods=len(df), freq="MS")

    return df
st.title(f"{selected_market} — Early Warning System (EWS)")
st.caption(
    "Quantitative Risk-Monitoring & Decision-Support Aid | "
    "Two-Month Lead Specification (t−2 → t)"
)
try:
    model = load_model(profile["model_path"])
    if df_active is None or df_active.empty:
        data_file = (
            profile.get("scored_path")
            or profile.get("data_path")
            or "data/ngx_t2_features.csv"
        )
        df = load_t2_data(data_file)
    else:
        df = parse_t2_dataframe(df_active.copy())
    
    
except Exception as exc:
    st.error(f"Missing artifact or scoring error: {exc}. Export your trained `rf_model` and t-2 CSV first.")
    st.stop()


# Replace the manual `features = profile["features"]` block with:
if hasattr(model, "feature_names_in_"):
    features = list(model.feature_names_in_)
else:
    features = profile["features"]

missing_cols = [c for c in features if c not in df.columns]
if missing_cols:
    st.error(f"Schema mismatch — missing t-2 predictors: {missing_cols}")
    st.stop()



X = df[features]
df["Crisis_Prob"] = model.predict_proba(X)[:, 1]
df["Alert_Triggered"] = (df["Crisis_Prob"] >= tau).astype(int)

latest = df.iloc[-1]
latest_prob = float(latest["Crisis_Prob"])
is_triggered = latest_prob >= tau


    
    
if "Crisis_Prob" not in df.columns:
  df["Crisis_Prob"] = model.predict_proba(df[features])[:, 1]

# Re-evaluate alert flag dynamically whenever the user moves the τ* slider in the UI
df["Alert_Triggered"] = (df["Crisis_Prob"] >= tau).astype(int)

# --- 4. Top KPI Strip ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Target Forecast Month (t)", latest["Target_Month"].strftime("%Y-%m"))
col2.metric(
    "Predicted Regime Risk P(t)",
    f"{latest_prob:.3f}",
    delta=f"{latest_prob - tau:+.3f} vs τ*",
    delta_color="inverse",
)
col3.metric("Calibrated Cutoff (τ*)", f"{tau:.2f}")
status_label = "ALERT" if is_triggered else "ROUTINE"
col4.metric("Surveillance Status", status_label)

if is_triggered:
    st.warning(
        f"**Elevated Fragility Detected (P = {latest_prob:.3f} ≥ τ* = {tau:.2f})** — "
        f"Initiate two-month lead macro-financial due diligence ({profile['regulator']})."
    )
else:
    st.info(
        f"**Below Operational Cutoff (P = {latest_prob:.3f} < τ* = {tau:.2f})** — "
        "Continue continuous probabilistic monitoring."
    )

# --- 5. Stage 2: Continuous Probabilistic Barometer ---
st.subheader("Stage 2: Continuous Probabilistic Risk Trajectory")
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=df["Target_Month"],
        y=df["Crisis_Prob"],
        mode="lines+markers",
        name="Predicted Crisis Probability P(t)",
        line=dict(color="#1f4e78", width=2.5),
    )
)

fig.add_hline(
    y=tau,
    line_dash="dash",
    line_color="#B22222",
    annotation_text=f"Calibrated Cutoff τ* = {tau:.2f}",
    annotation_position="top left",
    annotation_font=dict(size=12, color="#B22222"),
    annotation_yshift=8,
)
fig.update_layout(
    yaxis=dict(title="Predicted Probability", range=[0, 1]),
    xaxis_title="Target Month (t)",
    height=380,
    margin=dict(l=20, r=20, t=30, b=20),
)
st.plotly_chart(fig, use_container_width=True)

# --- 6. Stage 1 & Stage 3: Latest t-2 Inputs & Driver Diagnostics ---
left, right = st.columns(2)

with left:
    st.subheader("Stage 1: Latest t−2 Input Snapshot")
    snapshot = pd.DataFrame(
        {"Predictor (t−2)": features, "Observed Value": [latest[f] for f in features]}
    )
    st.dataframe(snapshot, use_container_width=True, hide_index=True)

with right:
    st.subheader("Stage 3: Model Feature Weights & Decision Guardrails")
    importances = pd.DataFrame(
        {"Predictor": features, "Gini Importance": model.feature_importances_}
    ).sort_values("Gini Importance", ascending=True)
    bar_fig = go.Figure(
        go.Bar(
            x=importances["Gini Importance"],
            y=importances["Predictor"],
            orientation="h",
            marker_color="#2e75b6",
        )
    )
    bar_fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(bar_fig, use_container_width=True)

st.caption(
    f"Governance Note: Cross-validated balanced accuracy = {profile['balanced_acc']:.4f}. "
    "Because monthly emerging-market series exhibit noise, rare crisis counts, and threshold/sample "
    "sensitivity, outputs serve strictly as a quantitative decision-support aid alongside macro due diligence."
)
