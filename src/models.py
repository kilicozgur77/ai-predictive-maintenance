"""Semi-supervised anomaly detection and RUL estimation models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


class BearingAnomalyPipeline:
    """Hybrid Semi-Supervised Autoencoder + Isolation Forest monitoring pipeline.

    Trained exclusively on healthy operating baseline windows so no fault labels
    are required during model calibration.
    """

    def __init__(self, random_state: int = 42, sigma_multiplier: float = 3.5) -> None:
        self.random_state = random_state
        self.sigma_multiplier = sigma_multiplier
        self.scaler = StandardScaler()
        self.autoencoder = MLPRegressor(
            hidden_layer_sizes=(10, 4, 10),
            activation="tanh",
            solver="adam",
            max_iter=800,
            random_state=random_state,
            early_stopping=False,
        )
        self.iforest = IsolationForest(
            n_estimators=150,
            contamination=0.02,
            random_state=random_state,
        )
        self.feature_columns: list[str] = []
        self.ae_threshold_: float = 0.0
        self.ae_baseline_mean_: float = 0.0
        self.ae_baseline_std_: float = 1.0

    def fit_baseline(self, healthy_features: pd.DataFrame) -> "BearingAnomalyPipeline":
        """Fit scaler, Autoencoder, and Isolation Forest on healthy baseline data."""
        self.feature_columns = list(healthy_features.columns)
        x_scaled = self.scaler.fit_transform(healthy_features[self.feature_columns])

        self.autoencoder.fit(x_scaled, x_scaled)
        self.iforest.fit(x_scaled)

        recon = self.autoencoder.predict(x_scaled)
        mse = np.mean((x_scaled - recon) ** 2, axis=1)
        self.ae_baseline_mean_ = float(np.mean(mse))
        self.ae_baseline_std_ = float(np.std(mse) + 1e-6)
        self.ae_threshold_ = self.ae_baseline_mean_ + self.sigma_multiplier * self.ae_baseline_std_
        return self

    def score(self, features: pd.DataFrame) -> pd.DataFrame:
        """Compute reconstruction error, Isolation Forest anomaly score, and Health Index."""
        x_scaled = self.scaler.transform(features[self.feature_columns])
        recon = self.autoencoder.predict(x_scaled)
        recon_mse = np.mean((x_scaled - recon) ** 2, axis=1)

        # Flip Isolation Forest decision_function so higher means more anomalous
        if_raw = self.iforest.decision_function(x_scaled)
        if_anomaly = -if_raw

        ae_alarm = recon_mse > self.ae_threshold_
        if_alarm = self.iforest.predict(x_scaled) == -1
        combined_alarm = ae_alarm | if_alarm

        # Log-scaled Health Index in [0, 100] tracks exponential MSE growth linearly across lifecycle
        ratio = np.maximum(recon_mse, self.ae_threshold_) / max(self.ae_threshold_, 1e-6)
        log_excess = np.maximum(0.0, np.log10(ratio))
        health_index = 100.0 * np.clip(1.0 - log_excess / 4.3, 0.0, 1.0)

        return pd.DataFrame(
            {
                "reconstruction_mse": recon_mse,
                "ae_threshold": self.ae_threshold_,
                "iforest_anomaly_score": if_anomaly,
                "ae_alarm": ae_alarm.astype(int),
                "iforest_alarm": if_alarm.astype(int),
                "combined_alarm": combined_alarm.astype(int),
                "health_index": np.clip(health_index, 0.0, 100.0),
            }
        )


def estimate_rul_series(
    hours: np.ndarray,
    health_index: np.ndarray,
    failure_health_threshold: float = 20.0,
    lookback_window: int = 15,
) -> np.ndarray:
    """Estimate Remaining Useful Life (hours) via rolling linear degradation slope."""
    n = len(hours)
    rul = np.full(n, np.nan, dtype=float)

    for idx in range(lookback_window, n):
        recent_hi = health_index[idx - lookback_window : idx + 1]
        recent_hr = hours[idx - lookback_window : idx + 1]
        if np.all(recent_hi > 95.0):
            continue
        slope, _ = np.polyfit(recent_hr, recent_hi, 1)
        if slope < -0.05:
            remaining = (recent_hi[-1] - failure_health_threshold) / (-slope)
            rul[idx] = float(np.clip(remaining, 0.0, 250.0))

    return rul
