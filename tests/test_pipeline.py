"""Unit tests for bearing kinematics, FFT extraction, and semi-supervised pipeline."""

import numpy as np

from src.models import BearingAnomalyPipeline, estimate_rul_series
from src.signal_processing import build_feature_matrix, compute_fft_spectrum
from src.telemetry import BearingConfig, simulate_lifecycle_run, simulate_vibration_window


def test_characteristic_frequencies_positive_and_ordered() -> None:
    cfg = BearingConfig()
    freqs = cfg.characteristic_frequencies(1500.0)
    assert np.isclose(freqs["shaft_hz"], 25.0)
    assert freqs["bpfo_hz"] < freqs["bpfi_hz"]
    assert freqs["bpfo_hz"] > freqs["shaft_hz"]


def test_fft_recovers_bpfo_peak_when_fault_present() -> None:
    cfg = BearingConfig()
    rpm = 1500.0
    bpfo = cfg.characteristic_frequencies(rpm)["bpfo_hz"]

    _, healthy = simulate_vibration_window(cfg, rpm=rpm, fault_severity=0.0, rng=np.random.default_rng(1))
    _, faulty = simulate_vibration_window(cfg, rpm=rpm, fault_severity=0.8, rng=np.random.default_rng(2))

    freqs, amp_h = compute_fft_spectrum(healthy, cfg.sample_rate_hz)
    _, amp_f = compute_fft_spectrum(faulty, cfg.sample_rate_hz)

    band = (freqs >= bpfo - 6.0) & (freqs <= bpfo + 6.0)
    assert np.max(amp_f[band]) > 4.0 * np.max(amp_h[band])


def test_semi_supervised_pipeline_detects_fault_with_low_false_positives() -> None:
    cfg = BearingConfig()
    windows, meta = simulate_lifecycle_run(
        cfg, total_hours=240, fault_onset_hour=150, base_rpm=1500.0, seed=7
    )
    feats = build_feature_matrix(windows, meta, cfg)

    pipeline = BearingAnomalyPipeline(random_state=7, sigma_multiplier=3.5)
    pipeline.fit_baseline(feats.iloc[:100])
    scores = pipeline.score(feats)

    unseen_healthy = scores.iloc[100:150]
    clear_fault = scores.iloc[180:]

    assert unseen_healthy["combined_alarm"].mean() <= 0.10
    assert clear_fault["combined_alarm"].mean() >= 0.90
    assert clear_fault["health_index"].mean() < unseen_healthy["health_index"].mean()

    rul = estimate_rul_series(meta["hour"].to_numpy(), scores["health_index"].to_numpy())
    assert np.any(~np.isnan(rul[180:]))
