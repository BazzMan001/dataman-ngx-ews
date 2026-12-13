from ews_engine import log_shadow_prediction,fetch_shadow_logs
import json
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import hmac
import hashlib

st.set_page_config(
    page_title="NGX Early Warning System (EWS)",
    layout="wide",
    initial_sidebar_state="expanded",
)




def _hash_password(password: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{password}".encode("utf-8")).hexdigest()


def verify_user_login(username: str, password: str) -> dict | None:
    users_cfg = st.secrets.get("auth_users", {})
    key = (username or "").strip().lower()
    user_entry = users_cfg.get(key)
    if not user_entry:
        return None

    salt = str(user_entry.get("salt", ""))
    expected_hash = str(user_entry.get("password_hash", ""))
    if not salt or not expected_hash:
        return None

    actual_hash = _hash_password(password or "", salt)
    if hmac.compare_digest(actual_hash, expected_hash):
        return {
            "username": key,
            "name": str(user_entry.get("name", key)),
            "actor_id": str(user_entry.get("actor_id", key)),
            "role": str(user_entry.get("role", "analyst")),
        }
    return None

def _oidc_configured() -> bool:
    if not hasattr(st, "secrets"):
        return False
    auth_cfg = st.secrets.get("auth", {})
    return bool(
        auth_cfg.get("client_id")
        and auth_cfg.get("client_secret")
        and auth_cfg.get("redirect_uri")
        and auth_cfg.get("cookie_secret")
        and auth_cfg.get("server_metadata_url")
    )


def _sync_oidc_user() -> dict | None:
    if not _oidc_configured():
        return None
    user_obj = getattr(st, "user", None)
    if user_obj is not None and getattr(user_obj, "is_logged_in", False):
        email = str(getattr(user_obj, "email", "") or "").strip().lower()
        name = str(getattr(user_obj, "name", "") or email or "OIDC Operator").strip()
        role_map = st.secrets.get("oidc_roles", {}) if hasattr(st, "secrets") else {}
        role = str(role_map.get(email, "auditor_viewer")).strip()
        oidc_profile = {
            "username": email,
            "name": name,
            "actor_id": email or name,
            "role": role,
            "auth_provider": "oidc",
        }
        st.session_state["auth_user"] = oidc_profile
        return oidc_profile
    return None


def get_current_actor() -> str:
    _sync_oidc_user()
    auth_user = st.session_state.get("auth_user")
    if isinstance(auth_user, dict):
        actor = str(auth_user.get("actor_id") or auth_user.get("username") or "").strip()
        if actor:
            return actor
    return "anonymous_viewer"



def render_top_auth_bar() -> None:
    _sync_oidc_user()
    auth_user = st.session_state.get("auth_user")
    oidc_enabled = _oidc_configured()

    with st.container(border=True):
        if isinstance(auth_user, dict):
            provider = auth_user.get("auth_provider", "credentials")
            col_info, col_role, col_out = st.columns([5, 2, 1.5])
            with col_info:
                st.markdown(
                    f"**Signed in:** {auth_user.get('name', 'Operator')} "
                    f"(`{auth_user.get('actor_id', 'unknown')}`)"
                )
            with col_role:
                st.markdown(f"Role: `{auth_user.get('role', 'analyst')}` · `{provider}`")
            with col_out:
                if st.button("Sign out", key="top_auth_sign_out", use_container_width=True):
                    st.session_state.pop("auth_user", None)
                    if provider == "oidc" and hasattr(st, "logout"):
                        st.logout()
                    else:
                        st.rerun()
            return

        st.caption(
            "Operator Authentication — Sign in via Google SSO or operator credentials to attribute shadow log writes."
        )
        if oidc_enabled and hasattr(st, "login"):
            if st.button("Sign in with Google", key="top_oidc_sign_in", type="primary"):
                st.login()

        with st.form("top_auth_login_form", clear_on_submit=True):
            col_user, col_pass, col_btn = st.columns([3, 3, 1.5])
            with col_user:
                username_in = st.text_input(
                    "Username",
                    placeholder="e.g. isiaka",
                    key="top_auth_username",
                )
            with col_pass:
                password_in = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter password",
                    key="top_auth_password",
                )
            with col_btn:
                st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
                submitted = st.form_submit_button("Sign in", use_container_width=True)

                if submitted:
                    verified = verify_user_login(username_in, password_in)
                    if verified:
                        verified["auth_provider"] = "credentials"
                        st.session_state["auth_user"] = verified
                        st.rerun()
                else:
                    st.error("Invalid username or password.")              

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
import streamlit as st
import numpy as np
import pandas as pd

def render_decision_support_simulator(
    model,
    X_features: pd.DataFrame,
    y_true: pd.Series = None,
    default_tau: float = 0.35
):
    """
    Renders an interactive Corporate Finance Threshold & Stress-Test Simulator
        flagged_count = 0
        _drift_metric_slot.metric("Drift / Extrapolation Flags", f"0 / {len(feature_cols)}")
    """
    st.markdown("---")
    st.subheader("🎛️ Quantitative Decision-Support & Stress Simulator")
    st.caption(
        "Simulate decision threshold sensitivity (τ*) and SVI market shocks to evaluate "
        "alert frequency and recommended corporate treasury posture."
)

    # --- 1. Interactive Controls ---
    col_ctrl1, col_ctrl2 = st.columns(2)
    with col_ctrl1:
        tau_sim = st.slider(
            "Decision Probability Threshold (τ*)",
            min_value=0.10,
            max_value=0.80,
            value=float(default_tau),
            step=0.05,
            help="Lower τ* increases crisis sensitivity (higher recall); higher τ* reduces false alarms."
)
    with col_ctrl2:
        svi_shock = st.slider(
            "Simulated SVI Shock (Standard Deviations)",
            min_value=-1.0,
            max_value=3.0,
            value=0.0,
            step=0.25,
            help="Applies an additive shock to the latest Lagged_Stand_Vola_Index reading."
)

    # --- 2. Run Baseline vs. Shocked Inference on Latest Observation ---
    latest_row = X_features.iloc[[-1]].copy()
    base_prob = float(model.predict_proba(latest_row)[0, 1])

    shocked_row = latest_row.copy()
    if "Lagged_Stand_Vola_Index" in shocked_row.columns:
        shocked_row["Lagged_Stand_Vola_Index"] = shocked_row["Lagged_Stand_Vola_Index"] + svi_shock

    shocked_prob = float(model.predict_proba(shocked_row)[0, 1])
    regime_triggered = shocked_prob >= tau_sim

    # --- 3. Historical Alert Frequency Across Dataset at Simulated τ* ---
    all_probs = model.predict_proba(X_features)[:, 1]
    simulated_flags = (all_probs >= tau_sim).astype(int)
    alert_rate_pct = float(simulated_flags.mean() * 100)
    total_alerts = int(simulated_flags.sum())

    # --- 4. Display Simulated Metrics ---
    m1, m2, m3 = st.columns(3)
    m1.metric(
        label="Simulated Crisis Probability",
        value=f"{shocked_prob:.1%}",
        delta=f"{(shocked_prob - base_prob):+.1%} vs. unshocked" if svi_shock != 0 else "Baseline reading",
        delta_color="inverse"
)
    m2.metric(
        label="Historical Alert Frequency",
        value=f"{total_alerts} / {len(X_features)} mos",
        delta=f"{alert_rate_pct:.1f}% of sample periods",
        delta_color="off"
)
    m3.metric(
        label="Simulated Regime Posture",
        value="HIGH VOLATILITY" if regime_triggered else "NORMAL REGIME",
        delta=f"Cutoff τ* = {tau_sim:.2f}",
        delta_color="inverse" if regime_triggered else "normal"
)

    # --- 5. Actionable Corporate Finance Decision Guidance ---
    if regime_triggered:
        st.error(
            f"**🚨 Treasury & Risk Action Required (Prob {shocked_prob:.1%} ≥ τ* {tau_sim:.2f}):** "
            "Increase defensive cash/liquidity buffers, tighten counterparty credit limits, "
            "and review FX/equity downside hedges ahead of projected volatility expansion."
)
    elif shocked_prob >= (tau_sim * 0.75):
        st.warning(
            f"**⚠️ Watchlist / Elevated Caution (Prob {shocked_prob:.1%} approaching τ* {tau_sim:.2f}):** "
            "Maintain standard liquidity ratios, monitor SVI drift thresholds closely, "
            "and pre-stage hedging lines without incurring immediate execution drag."
)
    else:
        st.success(
            f"**✅ Normal Operating Posture (Prob {shocked_prob:.1%} < τ* {tau_sim:.2f}):** "
            "Systemic volatility risk remains contained. Standard capital deployment and "
            "working-capital allocation policies apply."
)

    # --- 6. Optional Recall / Precision Trade-off Readout if Ground Truth Exists ---
    if y_true is not None and len(y_true) == len(X_features):
        y_arr = np.asarray(y_true).astype(int)
        tp = int(((simulated_flags == 1) & (y_arr == 1)).sum())
        fn = int(((simulated_flags == 0) & (y_arr == 1)).sum())
        fp = int(((simulated_flags == 1) & (y_arr == 0)).sum())

        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

        st.caption(
            f"**Historical Calibration Check at τ* = {tau_sim:.2f}:** "
            f"Crisis Recall = **{recall:.1%}** ({tp}/{tp + fn} events caught) | "
            f"Precision = **{precision:.1%}** ({fp} false alarms)"
)
from datetime import datetime, timezone
from pathlib import Path


def classify_alert_tier(prob: float, tau: float) -> tuple[str, str]:
    """
    Returns (tier_label, posture_summary) anchored to tau* and 0.75 * tau*.
    """
    watchlist_cutoff = 0.75 * tau
    if prob >= tau:
        return (
            "ALERT",
            f"Probability ({prob:.1%}) >= tau* ({tau:.2f}): Escalate for risk/treasury review.",
        )
    if prob >= watchlist_cutoff:
        return (
            "WATCHLIST",
            f"Probability ({prob:.1%}) in [{watchlist_cutoff:.1%}, {tau:.1%}): Elevated early-warning band; inspect t-2 drivers.",
        )
    return (
        "NORMAL",
        f"Probability ({prob:.1%}) < {watchlist_cutoff:.1%} (0.75 * tau*): Routine surveillance posture.",
    )


def compute_feature_drift_report(
    df_current: pd.DataFrame,
    df_baseline: pd.DataFrame,
    feature_cols: list[str],
    z_threshold: float = 2.5,
) -> pd.DataFrame:
    """
    Compares the latest row of df_current against df_baseline across feature_cols.
    Flags high |z|-score shift or values outside the historical baseline min-max range.
    """
    latest_row = df_current[feature_cols].iloc[-1]
    rows = []

    for col in feature_cols:
        base_series = pd.to_numeric(df_baseline[col], errors="coerce").dropna()
        curr_val = float(pd.to_numeric(latest_row[col], errors="coerce"))

        base_mean = float(base_series.mean())
        base_std = float(base_series.std(ddof=1))
        base_min = float(base_series.min())
        base_max = float(base_series.max())

        z_score = (curr_val - base_mean) / base_std if base_std > 0 else 0.0
        out_of_range = (curr_val < base_min) or (curr_val > base_max)
        high_z = abs(z_score) >= z_threshold

        if out_of_range or high_z:
            status = "Drift / Extrapolation"
        elif abs(z_score) >= 1.5:
            status = "Moderate Shift"
        else:
            status = "Within Baseline"

        rows.append(
            {
                "Feature": col,
                "Latest Value": round(curr_val, 4),
                "Baseline Mean": round(base_mean, 4),
                "|z|-Score": round(abs(z_score), 2),
                "Out of [Min, Max]": "Yes" if out_of_range else "No",
                "Status": status,
            }
        )

    return pd.DataFrame(rows)


def append_shadow_log(
    log_record: dict,
    log_path: str = "logs/ews_shadow_log.csv",
) -> Path:
    """
    Appends one shadow-mode diagnostic entry to logs/ews_shadow_log.csv.
    """
    path_obj = Path(log_path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    df_entry = pd.DataFrame([log_record])

    if path_obj.exists():
        df_entry.to_csv(path_obj, mode="a", header=False, index=False)
    else:
        df_entry.to_csv(path_obj, mode="w", header=True, index=False)

    return path_obj


def render_governance_panel(
    df_active: pd.DataFrame,
    df_baseline: pd.DataFrame,
    feature_cols: list[str],
    latest_prob: float,
    tau: float,
    svi_shock: float = 0.0,
    source_label: str = "baseline_2008_2024",
    date_col: str | None = None,
 ) -> None:
    """
    Renders multi-tier posture, feature drift diagnostics, and optional shadow-log recording.
    """
    latest_prob = 0.0 if latest_prob is None else float(latest_prob)
    tau = 0.35 if tau is None else float(tau)
    st.subheader("Model Governance, Drift & Shadow Log")
    if "classify_alert_tier" in locals() or "classify_alert_tier" in globals():
        tier, tier_msg = classify_alert_tier(latest_prob, tau)
    else:
        tier = (
            "ALERT"
            if float(latest_prob) >= float(tau)
            else ("WATCHLIST" if float(latest_prob) >= 0.75 * float(tau) else "ROUTINE")
        )
        tier_msg = f"Latest probability {float(latest_prob):.3f} vs cutoff {float(tau):.3f}."

    drift_df = pd.DataFrame()
    flagged_count = 0
    c1, c2, c3 = st.columns(3)
    c1.metric("Active Tier", tier)
    c2.metric("Watchlist Cutoff (0.75 * tau*)", f"{0.75 * tau:.1%}")
    _drift_metric_slot = c3.empty()
    _target_df = (
        df_active
        if ("df_active" in locals() and df_active is not None)
        else (df if "df" in locals() else None)
    )
    _base_df = (
        df_baseline
        if ("df_baseline" in locals() and df_baseline is not None)
        else (
            df_default
            if ("df_default" in locals() and df_default is not None)
            else None
        )
    )

    latest_period = "latest"
    drift_title = "Inspect Latest t-2 Feature Drift vs. Baseline"

    if _target_df is not None and not _target_df.empty:
        resolved_date_col = (
            date_col
            if (
                "date_col" in locals()
                and date_col
                and date_col in _target_df.columns
            )
            else (
                "Target_Month"
                if "Target_Month" in _target_df.columns
                else ("Date" if "Date" in _target_df.columns else None)
            )
        )
        if resolved_date_col:
            latest_period = str(_target_df[resolved_date_col].iloc[-1])
            _dt_last = pd.to_datetime(
                _target_df[resolved_date_col].iloc[-1], errors="coerce"
            )
            if pd.notna(_dt_last):
                latest_target_str = _dt_last.strftime("%Y-%m")
                latest_t2_str = (_dt_last - pd.DateOffset(months=2)).strftime(
                    "%Y-%m"
                )
                drift_title = (
                    f"Inspect Latest t-2 Feature Drift vs. Baseline "
                    f"({latest_target_str} | t-2: {latest_t2_str})"
                )
            else:
                drift_title = (
                    f"Inspect Latest t-2 Feature Drift vs. Baseline ({latest_period})"
                )
        else:
            latest_period = f"row_{len(_target_df) - 1}"
            drift_title = (
                f"Inspect Latest t-2 Feature Drift vs. Baseline ({latest_period})"
            )

    _drift_ready = (
        (
            "compute_feature_drift_report" in locals()
            or "compute_feature_drift_report" in globals()
        )
        and _target_df is not None
        and not _target_df.empty
        and _base_df is not None
        and "feature_cols" in locals()
        and feature_cols is not None
    )

    if _drift_ready:
        drift_df = compute_feature_drift_report(_target_df, _base_df, feature_cols)
        flagged_count = int((drift_df["Status"] == "Drift / Extrapolation").sum())
        _drift_metric_slot.metric("Drift / Extrapolation Flags", f"{flagged_count} / {len(feature_cols)}")
    else:
        drift_df = pd.DataFrame()
        flagged_count = 0
    if _drift_ready and drift_df is not None and not drift_df.empty:
      with st.expander(drift_title, expanded=False):
        st.dataframe(drift_df, use_container_width=True, hide_index=True)
        st.caption(
            "Statuses: `Within Baseline` (|z| < 1.5 and within [min, max]),"
            " `Moderate Shift` (1.5 <= |z| < 2.5 within range), `Drift /"
            " Extrapolation` (|z| >= 2.5 or outside historical [min, max])."
        )   


    configured_pin = (
        str(st.secrets.get("SHADOW_LOG_PIN", "")).strip()
        if hasattr(st, "secrets")
        else ""
    )

    current_actor = get_current_actor()
    st.session_state["shadow_actor"] = current_actor
    actor_input = st.text_input(
            "Logged By (Actor ID)",
            value=current_actor,
            key=f"shadow_actor_input_{current_actor}",
            disabled=True,
            help="Recorded in audit exports and public.ews_shadow_logs.actor.",
        ).strip() or current_actor

    flagged_list = ""
    if (
        "drift_df" in locals()
        and isinstance(drift_df, pd.DataFrame)
        and not drift_df.empty
        and "Status" in drift_df.columns
    ):
        flagged_rows = drift_df[drift_df["Status"] == "Drift / Extrapolation"]
        if not flagged_rows.empty:
            label_col = next(
                (
                    c
                    for c in ("Feature", "Predictor", "Variable", "column")
                    if c in flagged_rows.columns
                ),
                None,
            )
            if label_col:
                flagged_list = ", ".join(flagged_rows[label_col].astype(str).tolist())

    generated_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    snapshot_record = {
        "actor": st.session_state["shadow_actor"],
        "target_month": str(latest_period),
        "predicted_prob": round(float(latest_prob), 6),
        "cutoff": round(float(tau), 4),
        "alert_status": str(tier),
        "drift_flag_count": int(flagged_count),
        "flagged_features": flagged_list,
        "source_mode": str(source_label),
        "svi_shock_sd": round(float(svi_shock), 4),
        "generated_at_utc": generated_utc,
    }

    snapshot_csv_bytes = pd.DataFrame([snapshot_record]).to_csv(index=False).encode("utf-8")
    safe_period_slug = str(latest_period).split()[0].replace("/", "-")

    entered_pin = ""
    if configured_pin:
        entered_pin = st.text_input(
            "Shadow Log PIN (Official Database Write)",
            type="password",
            key="shadow_log_pin_input",
            help="Required to commit official entries to Supabase. Client CSV export below requires no PIN.",
        ).strip()

    col_db, col_export = st.columns(2)
    with col_db:
        log_clicked = st.button(
            "Log Shadow Snapshot",
            key="log_ews_shadow_btn",
            use_container_width=True,
        )
    with col_export:
        st.download_button(
            label="Download Snapshot CSV",
            data=snapshot_csv_bytes,
            file_name=f"ngx_ews_snapshot_{safe_period_slug}.csv",
            mime="text/csv",
            key="download_ews_snapshot_btn",
            use_container_width=True,
            help="Download a local, timestamped audit record of this run without writing to Supabase.",
        )

    if log_clicked:
        auth_user = st.session_state.get("auth_user")
        if not auth_user:
            st.error("Please sign in at the top of the page before logging a shadow snapshot.")
        elif auth_user.get("role") not in {"lead_analyst", "analyst"}:
            st.error("Your account role does not have permission to write shadow logs.")
        elif configured_pin and not hmac.compare_digest(entered_pin, configured_pin):
            st.error("Invalid Shadow Log PIN. Snapshot was not logged.")
        else:
            current_actor = get_current_actor()
            db_record = {
                "actor": current_actor,
                "target_month": snapshot_record["target_month"],
                "predicted_prob": snapshot_record["predicted_prob"],
                "cutoff": snapshot_record["cutoff"],
                "alert_status": snapshot_record["alert_status"],
                "drift_flag_count": snapshot_record["drift_flag_count"],
                "flagged_features": snapshot_record["flagged_features"],
                "source_mode": snapshot_record["source_mode"],
                "payload": {
                    "logged_at_utc": generated_utc,
                    "svi_shock_sd": snapshot_record["svi_shock_sd"],
                    "authenticated_name": auth_user.get("name"),
                    "authenticated_role": auth_user.get("role"),
                },
            }
            backend_used = log_shadow_prediction(
                record=db_record,
                supabase_url=(
                    st.secrets.get("SUPABASE_URL") if hasattr(st, "secrets") else None
                ),
                supabase_key=(
                    st.secrets.get("SUPABASE_KEY") if hasattr(st, "secrets") else None
                ),
            )
            if backend_used == "supabase":
                st.success(f"Shadow entry logged to Supabase by `{current_actor}`.")
                    
            else:
                st.warning("Logged to local CSV fallback (`logs/ews_shadow_log.csv`).")
    with st.expander("Shadow Log Audit History (Read-Only)", expanded=False):
      st.button("Refresh Audit Log", key="refresh_shadow_audit_btn")
      audit_df, audit_source = fetch_shadow_logs(
          supabase_url=(
              st.secrets.get("SUPABASE_URL") if hasattr(st, "secrets") else None
          ),
          supabase_key=(
              st.secrets.get("SUPABASE_KEY") if hasattr(st, "secrets") else None
          ),
          limit=25,
      )
      if audit_df.empty:
        st.info("No shadow log entries found yet.")
      else:
        st.dataframe(audit_df, use_container_width=True, hide_index=True)
        st.caption(
            f"Showing latest {len(audit_df)} records from `{audit_source}`"
            " (read-only)."
        )
      if not audit_df.empty:
        raw_model = st.session_state.get("selected_model", "ngx")
        model_slug = (
            str(raw_model).split()[0].lower() if raw_model else "ngx"
        )
        raw_month = st.session_state.get("target_month", "all")
        target_month_slug = str(raw_month).strip() if raw_month else "all"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        custom_filename = (
            f"ngx_ews_audit_{model_slug}_{target_month_slug}_{stamp}.csv"
        )
        st.download_button(
            label="Download Audit Log CSV",
            data=audit_df.to_csv(index=False).encode("utf-8"),
            file_name=custom_filename,
            mime="text/csv",
            key="download_audit_log_csv",
        )
    
          
        
  
        


def validate_and_prepare_t2_csv(source) -> tuple[pd.DataFrame, str | None]:
    """
    Validates a t-2 CSV file/path or DataFrame for schema completeness,
    numeric coercion, date sorting, and missing/infinite values.
    Returns (prepared_df, date_col_used). Calls st.stop() on invalid inputs.
    """
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        try:
            df = pd.read_csv(source)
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

    # 3. Check missing or infinite values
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
@st.cache_data
def load_default_t2_data(path: str = "data/ngx_t2_features.csv") -> pd.DataFrame:
    df_init = pd.read_csv(path)
    # Optional: rename columns here if your default CSV uses unlagged names, e.g.:
    # df_init = df_init.rename(columns=DEFAULT_COLUMN_MAP)
    return df_init

@st.cache_resource
def load_ews_model(path: str = "models/ngx_rf_model.joblib"):
    return joblib.load(path)

# Top-level loading before validation & scoring
df_default = load_default_t2_data("data/ngx_t2_features.csv")
model = load_ews_model("models/ngx_rf_model.joblib")

# Choose uploaded CSV if provided, otherwise fall back to baseline dataset


        
        
 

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
# Load default data & model before the uploaded_csv branch
df_default = load_default_t2_data("data/ngx_t2_features.csv")
model = load_ews_model("models/ngx_rf_model.joblib")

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
# ... after if uploaded_csv is not None: ... else: ... and after scoring `probs` ...
# Ensure chronological order after df_active is resolved
dt_col = date_col if (date_col and date_col in df_active.columns) else (
    "Target_Month" if "Target_Month" in df_active.columns else "Date"
)
dt_parsed = pd.to_datetime(df_active[dt_col], errors="coerce")
valid = dt_parsed.notna()
df = (
    df_active.loc[valid]
    .assign(_dt=dt_parsed.loc[valid])
    .sort_values("_dt")
    .reset_index(drop=True)
)

# Score probabilities on the sorted `df` (ensure `model` and `features` are defined above)

month_labels = df["_dt"].dt.strftime("%Y-%m").tolist()
selected_month = st.sidebar.select_slider(
    "Target Forecast Month (t)",
    options=month_labels,
    value=month_labels[-1],
    help="Scrub across available target months (t) to inspect historical or uploaded rows.",
)

selected_idx = month_labels.index(selected_month)
selected_row = df.iloc[selected_idx]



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
# Right after your main app title/header (before or after sidebar setup, in the main body):
render_top_auth_bar()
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
    
probs = model.predict_proba(df[features])[:, 1]
selected_prob = float(probs[selected_idx])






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
# ... after st.plotly_chart(fig, use_container_width=True) in Stage 2 ...
model = load_ews_model("models/ngx_rf_model.joblib")
sim_source = df_active
if not all(c in sim_source.columns for c in REQUIRED_T2_FEATURES):
    if "df_default" in locals() and all(c in df_default.columns for c in REQUIRED_T2_FEATURES):
        sim_source = df_default
    else:
        st.warning(
            "Simulator skipped: active dataset does not contain the 9 required t-2 predictor columns. "
            f"Available columns: {list(sim_source.columns)}"
        )
        sim_source = None

if sim_source is not None:
    y_col = (
        "Volatility_Regime"
        if "Volatility_Regime" in sim_source.columns
        else ("Target" if "Target" in sim_source.columns else None)
    )
    render_decision_support_simulator(
        model=model,
        X_features=sim_source[REQUIRED_T2_FEATURES],
        y_true=sim_source[y_col] if y_col is not None else None,
        default_tau=float(tau) if "tau" in locals() else 0.35,
)
current_svi_shock = float(svi_shock) if "svi_shock" in locals() else 0.0
current_tau = float(tau) if "tau" in locals() else 0.35

X_gov = df_active[REQUIRED_T2_FEATURES].copy()
if current_svi_shock != 0.0 and "Lagged_Stand_Vola_Index" in X_gov.columns:
    svi_sd = float(pd.to_numeric(df_default["Lagged_Stand_Vola_Index"], errors="coerce").std(ddof=1))
    if np.isfinite(svi_sd) and svi_sd > 0:
        X_gov["Lagged_Stand_Vola_Index"] = X_gov["Lagged_Stand_Vola_Index"] + (current_svi_shock * svi_sd)

sim_latest_prob = float(model.predict_proba(X_gov.iloc[[-1]])[:, 1][0])

source_tag = (
    "custom_upload"
    if ("uploaded_csv" in locals() and uploaded_csv is not None)
    else "baseline_2008_2024"
)

render_governance_panel(
    df_active=df_active,
    df_baseline=df_default,
    feature_cols=REQUIRED_T2_FEATURES,
    latest_prob=sim_latest_prob,
    tau=current_tau,
    svi_shock=current_svi_shock,
    source_label=source_tag,
    date_col=date_col if "date_col" in locals() else None,
)



# --- 6. Stage 1 & Stage 3: Latest t-2 Inputs & Driver Diagnostics ---

# Top KPI row
delta_vs_tau = float(selected_prob) - float(tau)
is_alert = float(selected_prob) >= float(tau)
status_label = "ALERT" if is_alert else "ROUTINE"    
k1, k2, k3, k4 = st.columns(4)
k1.metric("Target Forecast Month (t)", selected_month)
k2.metric("Predicted Regime Risk P(t)", f"{selected_prob:.3f}", delta=f"{delta_vs_tau:+.3f} vs τ*")
k3.metric("Calibrated Cutoff (τ*)", f"{float(tau):.2f}")
k4.metric("Surveillance Status", status_label)

left, right = st.columns(2)
with left:
    st.subheader(f"Stage 1: t-2 Input Snapshot ({selected_month})")
    snapshot = pd.DataFrame(
        {"Predictor (t-2)": features, "Observed Value": [selected_row[f] for f in features]}
    )
    st.dataframe(snapshot, use_container_width=True, hide_index=True)
with right:
        st.subheader("Stage 3: Model Feature Weights (Gini Importance)")
        importances = pd.DataFrame(
            {"Predictor": features, "Gini Importance": model.feature_importances_}
        ).sort_values("Gini Importance", ascending=True)

        max_imp = float(importances["Gini Importance"].max()) if len(importances) > 0 else 0.15
        x_upper = max(0.16, max_imp * 1.12)

        bar_fig = go.Figure(
            go.Bar(
                x=importances["Gini Importance"],
                y=importances["Predictor"],
                orientation="h",
                marker_color="#2e75b6",
            )
        )
        bar_fig.update_layout(
            xaxis=dict(
                title="Gini Importance (Mean Decrease in Impurity)",
                range=[0, x_upper],
                automargin=True,
            ),
            yaxis=dict(
                title="t-2 Predictor",
                automargin=True,
            ),
            height=340,
            margin=dict(l=20, r=30, t=12, b=20),
        )
        st.plotly_chart(bar_fig, use_container_width=True)
        st.caption(
            "Displays in-model Gini impurity importance (model.feature_importances_) across the nine t-2 "
            "predictors. Out-of-time permutation importance is evaluated separately in the research notebook "
            "to assess empirical out-of-sample sensitivity."
        )



st.caption(
    f"Governance Note: Cross-validated balanced accuracy = {profile['balanced_acc']:.4f}. "
    "Because monthly emerging-market series exhibit noise, rare crisis counts, and threshold/sample "
    "sensitivity, outputs serve strictly as a quantitative decision-support aid alongside macro due diligence."
)
