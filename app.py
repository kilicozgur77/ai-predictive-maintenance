"""Interactive Streamlit Condition Monitoring & Predictive Maintenance Dashboard."""

import numpy as np
import pandas as pd
import streamlit as st

from src.models import BearingAnomalyPipeline
from src.signal_processing import build_feature_matrix, compute_fft_spectrum, extract_vibration_features
from src.telemetry import BearingConfig, simulate_lifecycle_run, simulate_vibration_window

st.set_page_config(
    page_title="Industrial AI Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
)

st.title("⚙️ Industrial AI — Rotating Machinery Predictive Maintenance")
st.caption("Dipl.-Ing. (TU) Özgür Kılıç | Semi-Supervised Autoencoder + Isolation Forest + FFT Spectral Analysis")


@st.cache_resource
def load_trained_pipeline() -> tuple[BearingConfig, BearingAnomalyPipeline]:
    """Train baseline pipeline once on simulated healthy operating windows."""
    cfg = BearingConfig()
    windows, meta = simulate_lifecycle_run(cfg, total_hours=150, fault_onset_hour=150, seed=42)
    feats = build_feature_matrix(windows, meta, cfg)
    model = BearingAnomalyPipeline(random_state=42, sigma_multiplier=3.5).fit_baseline(feats)
    return cfg, model


config, pipeline = load_trained_pipeline()

with st.sidebar:
    st.header("Operating & Fault Controls")
    rpm = st.slider("Shaft Speed (RPM)", min_value=900, max_value=2400, value=1500, step=50)
    fault_severity = st.slider("Outer-Race Spalling Severity", min_value=0.0, max_value=1.0, value=0.45, step=0.05)
    noise_std = st.slider("Sensor Noise Std (g)", min_value=0.05, max_value=0.35, value=0.12, step=0.01)

rng = np.random.default_rng(123)
t_s, signal = simulate_vibration_window(config, rpm=float(rpm), fault_severity=fault_severity, noise_std=noise_std, rng=rng)
char_freqs = config.characteristic_frequencies(float(rpm))

temp_c = 46.5 + 22.0 * (fault_severity ** 1.2)
current_a = 14.2 + 3.4 * (fault_severity ** 1.4)

feat_dict = extract_vibration_features(signal, config, float(rpm))
feat_dict["temperature_c"] = temp_c
feat_dict["current_a"] = current_a
result = pipeline.score(pd.DataFrame([feat_dict])).iloc[0]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Health Index", f"{result['health_index']:.1f}%")
col2.metric("Reconstruction MSE", f"{result['reconstruction_mse']:.4f}", delta=f"Thr: {result['ae_threshold']:.4f}")
col3.metric("Bearing Temp", f"{temp_c:.1f} °C")
col4.metric("Machine Status", "⚠️ ANOMALY ALARM" if result["combined_alarm"] == 1 else "✅ HEALTHY")

left, right = st.columns(2)
with left:
    st.subheader("Time-Domain Acceleration (g)")
    st.line_chart(pd.DataFrame({"Acceleration (g)": signal[:800]}, index=t_s[:800] * 1000))

with right:
    st.subheader("FFT Frequency Spectrum (Hz)")
    freqs, amps = compute_fft_spectrum(signal, config.sample_rate_hz)
    mask = freqs <= 500.0
    st.line_chart(pd.DataFrame({"Amplitude (g)": amps[mask]}, index=np.round(freqs[mask], 1)))

st.info(
    f"**Characteristic Bearing Frequencies @ {rpm} RPM:** "
    f"1x Shaft = `{char_freqs['shaft_hz']:.2f} Hz` | "
    f"BPFO = `{char_freqs['bpfo_hz']:.2f} Hz` | "
    f"BPFI = `{char_freqs['bpfi_hz']:.2f} Hz`"
)
