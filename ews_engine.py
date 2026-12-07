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
