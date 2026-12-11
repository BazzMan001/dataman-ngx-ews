import logging
import smtplib
from email.message import EmailMessage
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Optional

# Configure robust logging for production deployment
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("EWSEngine")

@dataclass
class EWSConfig:
    """Configuration management class for system thresholds and SMTP settings."""
    quantile: float = 0.90
    lookback_months: int = 12
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 465
    sender_email: Optional[str] = None
    recipient_email: Optional[str] = None
    smtp_password: Optional[str] = None


class VolatilityAnalyzer:
    """Handles range-based volatility calculations (Garman-Klass) and conversion to SVI."""
    def __init__(self):
        logger.info("VolatilityAnalyzer initialized successfully.")

    def compute_garman_klass_to_svi(self, df: pd.DataFrame, rolling_window: int = 20) -> pd.Series:
        """
        Computes Garman-Klass volatility and converts it to the Standardized Volatility Index (SVI).
        """
        try:
            logger.info("Computing Garman-Klass volatility and converting to SVI...")
            required_cols = ['High', 'Low', 'Close', 'Open']
            for col in required_cols:
                if col not in df.columns:
                    raise ValueError(f"Missing required dataframe column: {col}")
            
            # 1. Compute raw Garman-Klass volatility
            log_hl = (np.log(df['High'] / df['Low'])) ** 2
            log_co = (np.log(df['Close'] / df['Open'])) ** 2
            gk_vol = np.sqrt(0.5 * log_hl - (2 * np.log(2) - 1) * log_co)
            
            # 2. Convert to Standardized Volatility Index (SVI) via rolling z-score or scaling
            # (Using rolling mean and standard deviation to normalize dynamically)
            rolling_mean = gk_vol.rolling(window=rolling_window).mean()
            rolling_std = gk_vol.rolling(window=rolling_window).std()
            
            svi = (gk_vol - rolling_mean) / rolling_std
            
            # Fill initial NaN values resulting from rolling window with 0 or expanding stats
            svi = svi.fillna(0.0)
            
            logger.info("Successfully converted Garman-Klass volatility to SVI.")
            return svi
            
        except Exception as e:
            logger.error(f"Error during GK-to-SVI conversion: {e}")
            raise

class DriftMonitor:
    """Monitors distribution shifts and rolling feature/target thresholds."""
    def __init__(self, config: EWSConfig):
        self.config = config
        self.current_threshold = None
        logger.info("DriftMonitor initialized successfully.")

    def calculate_new_threshold(self, df: pd.DataFrame) -> float:
        """Calculates dynamic rolling threshold safely."""
        try:
            logger.info("Calculating dynamic threshold from production data streams.")
            self.current_threshold = df.quantile(self.config.quantile)
            return self.current_threshold
        except Exception as e:
            logger.error(f"Error calculating drift threshold: {e}")
            raise

class EWSEnginePipeline:
    """Production orchestration pipeline managing inference, feature analysis, and alerting."""
    def __init__(self, model, config: EWSConfig):
        self.model = model
        self.config = config
        self.analyzer = VolatilityAnalyzer()
        self.monitor = DriftMonitor(config)
        logger.info("EWSEnginePipeline fully initialized.")

    def send_alert_notification(self, subject: str, message_body: str):
        """Sends automated email alerts with built-in error handling."""
        if not all([self.config.sender_email, self.config.recipient_email, self.config.smtp_password]):
            logger.warning("SMTP credentials incomplete. Skipping email dispatch.")
            return

        try:
            msg = EmailMessage()
            msg.set_content(message_body)
            msg['Subject'] = f"🚨 EWS Alert: {subject}"
            msg['From'] = self.config.sender_email
            msg['To'] = self.config.recipient_email

            with smtplib.SMTP_SSL(self.config.smtp_host, self.config.smtp_port) as server:
                server.login(self.config.sender_email, self.config.smtp_password)
                server.send_message(msg)
            
            logger.info("Automated alert notification sent successfully.")
        except Exception as e:
            logger.error(f"Failed to dispatch alert notification: {e}")

    def evaluate_incoming_data(self, X_live: np.ndarray) -> np.ndarray:
        """Evaluates live incoming feature vectors and triggers alerts on systemic crisis prediction."""
        try:
            logger.info("Running inference on incoming production data vector...")
            predictions = self.model.predict(X_live)
            
            if 1.0 in predictions:
                logger.warning("Systemic stress regime detected! Initiating automated alert protocols.")
                self.send_alert_notification(
                    subject="High Volatility Regime Triggered",
                    message_body="The Multi-Factor Early Warning System has detected a transition into a High Volatility Regime based on incoming production indicators. Immediate portfolio risk management is advised."
                )
            else:
                logger.info("Market conditions stable. No crisis triggers identified.")
                
            return predictions
        except Exception as e:
            logger.error(f"Error during production model inference and evaluation: {e}")
            raise
import json
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

FEATURES_T2 = [
    "Lagged_Stand_Vola_Index",
    "Lagged_Log_Volume",
    "Lagged_NSE_ASI_Return",
    "Lagged_Oil_Vola",
    "Lagged_Oil_Fluct",
    "Lagged_FX_Vola",
    "Lagged_FX_Trend",
    "Lagged_M2_Growth",
    "Lagged_Inflation",
]


def atomic_write_csv(df: pd.DataFrame, target_path: Path) -> None:
    """Write CSV via a temp file and atomic replace so Streamlit never reads a half-written file."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(".csv.tmp")
    df.to_csv(tmp_path, index=False)
    tmp_path.replace(target_path)
def run_scoring_pipeline(
    t2_feature_df: pd.DataFrame,
    model_path: str = "models/ngx_rf_model.joblib",
    scored_out_path: str = "data/ngx_t2_scored.csv",
    status_out_path: str = "data/ews_run_status.json",
    tau: float = 0.35,
) -> pd.DataFrame:
    """Score pre-aligned t-2 features using rf_model and publish scored outputs for the dashboard."""
    df = t2_feature_df.copy()
    df["Target_Month"] = pd.to_datetime(df["Target_Month"])
    df = df.sort_values("Target_Month").reset_index(drop=True)

    missing_cols = [c for c in ["Target_Month", *FEATURES_T2] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in t-2 dataset: {missing_cols}")

    if df[FEATURES_T2].isna().any().any():
        raise ValueError("NaN values detected in t-2 predictors; resolve upstream lag/fill before scoring.")

    model = joblib.load(model_path)
    probs = model.predict_proba(df[FEATURES_T2])[:, 1]

    df["Crisis_Prob"] = probs
    df["Alert_Triggered"] = (df["Crisis_Prob"] >= tau).astype(int)

    out_csv = Path(scored_out_path)
    atomic_write_csv(df, out_csv)
    latest = df.iloc[-1]
    status_payload = {
        "last_run_utc": datetime.now(timezone.utc).isoformat(),
        "model_artifact": model_path,
        "scored_file": str(out_csv),
        "n_rows": int(len(df)),
        "latest_target_month": latest["Target_Month"].strftime("%Y-%m"),
        "latest_crisis_prob": round(float(latest["Crisis_Prob"]), 4),
        "tau_cutoff": float(tau),
        "latest_alert_triggered": int(latest["Alert_Triggered"]),
        "total_historical_alerts": int(df["Alert_Triggered"].sum()),
    }

    status_path = Path(status_out_path)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(status_payload, indent=2), encoding="utf-8")

    return df


from datetime import datetime, timezone
import json
from pathlib import Path
import pandas as pd
import requests



        
            
        
def log_shadow_prediction(
    record: dict,
    supabase_url: str | None = None,
    supabase_key: str | None = None,
    local_csv_path: str = "logs/ews_shadow_log.csv",
) -> str:
    """Persist shadow log entry to Supabase, falling back to local CSV."""
    row = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "actor": str(record.get("actor", "anonymous")),
        "target_month": str(record.get("target_month", "")),
        "predicted_prob": (
            float(record["predicted_prob"])
            if record.get("predicted_prob") is not None
            else None
        ),
        "cutoff": (
            float(record["cutoff"])
            if record.get("cutoff") is not None
            else None
        ),
        "alert_status": str(record.get("alert_status", "")),
        "drift_flag_count": int(record.get("drift_flag_count", 0)),
        "flagged_features": str(record.get("flagged_features", "")),
        "source_mode": str(record.get("source_mode", "baseline")),
        "payload": record.get("payload", {}),
    }

    if supabase_url and supabase_key:
        url = f"{supabase_url.rstrip('/')}/rest/v1/ews_shadow_logs"
        headers = {
            "apikey": supabase_key,
            "Content-Type": "application/json",
            "Prefer": "return=minimal",
        }
        if not str(supabase_key).startswith("sb_secret_"):
            headers["Authorization"] = f"Bearer {supabase_key}"
        try:
            response = requests.post(
                url, headers=headers, data=json.dumps(row), timeout=10
            )
            if response.status_code in (200, 201, 204):
                return "supabase"
            logging.warning(
                "Supabase insert failed (%s): %s",
                response.status_code,
                response.text,
            )
        except requests.RequestException as exc:
            logging.warning("Supabase request exception: %s", exc)

    csv_path = Path(local_csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    flat_row = {**row, "payload": json.dumps(row["payload"])}
    pd.DataFrame([flat_row]).to_csv(
        csv_path, mode="a", header=not csv_path.exists(), index=False
    )
    return "local_csv"
def fetch_shadow_logs(
    supabase_url: str | None = None,
    supabase_key: str | None = None,
    local_csv_path: str = "logs/ews_shadow_log.csv",
    limit: int = 25,
) -> tuple[pd.DataFrame, str]:
    """Fetch recent shadow-log records from Supabase, falling back to local CSV."""
    cols = [
        "id",
        "created_at",
        "actor",
        "target_month",
        "predicted_prob",
        "cutoff",
        "alert_status",
        "drift_flag_count",
        "flagged_features",
        "source_mode",
    ]
    if supabase_url and supabase_key:
        url = f"{supabase_url.rstrip('/')}/rest/v1/ews_shadow_logs"
        headers = {
            "apikey": supabase_key,
            "Accept": "application/json",
        }
        if not str(supabase_key).startswith("sb_secret_"):
            headers["Authorization"] = f"Bearer {supabase_key}"
        params = {
            "select": ",".join(cols),
            "order": "created_at.desc",
            "limit": str(int(limit)),
        }
        try:
            response = requests.get(url, headers=headers, params=params, timeout=10)
            if response.status_code == 200:
                rows = response.json()
                return pd.DataFrame(rows, columns=cols), "supabase"
            logging.warning(
                "Supabase fetch failed (%s): %s",
                response.status_code,
                response.text,
            )
        except requests.RequestException as exc:
            logging.warning("Supabase fetch exception: %s", exc)

    csv_path = Path(local_csv_path)
    if csv_path.exists():
        df_local = pd.read_csv(csv_path)
        available = [c for c in cols if c in df_local.columns]
        return df_local[available].tail(limit).iloc[::-1], "local_csv"

    return pd.DataFrame(columns=cols), "none"