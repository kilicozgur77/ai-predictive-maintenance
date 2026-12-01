"""End-to-end training, evaluation, and engineering chart generation script."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_score, recall_score, roc_auc_score

from src.models import BearingAnomalyPipeline, estimate_rul_series
from src.signal_processing import build_feature_matrix, compute_fft_spectrum
from src.telemetry import BearingConfig, simulate_lifecycle_run, simulate_vibration_window

ASSETS_DIR = Path(__file__).parent / "assets"


def _plot_time_and_fft(config: BearingConfig, out_path: Path) -> None:
    """Compare healthy vs. faulty bearing vibration in time and FFT frequency domains."""
    rpm = 1500.0
    char_freqs = config.characteristic_frequencies(rpm)
    rng_h = np.random.default_rng(10)
    rng_f = np.random.default_rng(11)

    t_h, sig_h = simulate_vibration_window(config, rpm=rpm, fault_severity=0.0, rng=rng_h)
    t_f, sig_f = simulate_vibration_window(config, rpm=rpm, fault_severity=0.72, rng=rng_f)

    f_h, amp_h = compute_fft_spectrum(sig_h, config.sample_rate_hz)
    f_f, amp_f = compute_fft_spectrum(sig_f, config.sample_rate_hz)

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Time domain - Healthy
    axes[0, 0].plot(t_h[:800] * 1000, sig_h[:800], color="#16a34a", linewidth=1.0)
    axes[0, 0].set_title("Healthy Bearing — Time-Domain Vibration", fontweight="bold")
    axes[0, 0].set_xlabel("Time (ms)")
    axes[0, 0].set_ylabel("Acceleration (g)")
    axes[0, 0].set_ylim(-2.2, 2.2)
    axes[0, 0].grid(alpha=0.25)

    # Time domain - Faulty
    axes[0, 1].plot(t_f[:800] * 1000, sig_f[:800], color="#dc2626", linewidth=1.0)
    axes[0, 1].set_title("Outer-Race Spalling (Severity 0.72) — Time Domain", fontweight="bold")
    axes[0, 1].set_xlabel("Time (ms)")
    axes[0, 1].set_ylabel("Acceleration (g)")
    axes[0, 1].set_ylim(-2.2, 2.2)
    axes[0, 1].grid(alpha=0.25)

    # FFT - Healthy
    mask = f_h <= 450.0
    axes[1, 0].plot(f_h[mask], amp_h[mask], color="#15803d", linewidth=1.2)
    axes[1, 0].axvline(char_freqs["shaft_hz"], color="#2563eb", linestyle="--", alpha=0.8, label=f"1x Shaft ({char_freqs['shaft_hz']:.1f} Hz)")
    axes[1, 0].set_title("Healthy Bearing — FFT Frequency Spectrum", fontweight="bold")
    axes[1, 0].set_xlabel("Frequency (Hz)")
    axes[1, 0].set_ylabel("Amplitude (g)")
    axes[1, 0].set_ylim(0, 0.85)
    axes[1, 0].legend(loc="upper right", fontsize=8.5)
    axes[1, 0].grid(alpha=0.25)

    # FFT - Faulty
    axes[1, 1].plot(f_f[mask], amp_f[mask], color="#b91c1c", linewidth=1.2)
    axes[1, 1].axvline(char_freqs["shaft_hz"], color="#2563eb", linestyle="--", alpha=0.75, label=f"1x Shaft ({char_freqs['shaft_hz']:.1f} Hz)")
    axes[1, 1].axvline(char_freqs["bpfo_hz"], color="#ea580c", linestyle="--", linewidth=1.4, label=f"BPFO ({char_freqs['bpfo_hz']:.1f} Hz)")
    axes[1, 1].axvline(2.0 * char_freqs["bpfo_hz"], color="#9333ea", linestyle=":", linewidth=1.4, label=f"2x BPFO ({2.0 * char_freqs['bpfo_hz']:.1f} Hz)")
    axes[1, 1].set_title("Faulty Bearing — FFT Bearing Defect Harmonics", fontweight="bold")
    axes[1, 1].set_xlabel("Frequency (Hz)")
    axes[1, 1].set_ylabel("Amplitude (g)")
    axes[1, 1].set_ylim(0, 0.85)
    axes[1, 1].legend(loc="upper right", fontsize=8.5)
    axes[1, 1].grid(alpha=0.25)

    fig.suptitle(
        "Industrial Vibration Diagnostics: Time-Domain vs. FFT Spectral Signature",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_anomaly_detection(hours, scores, fault_onset_hour: int, first_alarm_hour: int, out_path: Path) -> None:
    """Plot Autoencoder reconstruction MSE and Isolation Forest anomaly score over time."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 6.8), sharex=True, dpi=160)

    ax1.plot(hours, scores["reconstruction_mse"], color="#1d4ed8", linewidth=1.5, label="Autoencoder Reconstruction MSE")
    ax1.axhline(scores["ae_threshold"].iloc[0], color="#dc2626", linestyle="--", linewidth=1.4, label=f"Calibrated 3.5σ Threshold ({scores['ae_threshold'].iloc[0]:.3f})")
    ax1.axvline(fault_onset_hour, color="#475569", linestyle=":", linewidth=1.3, label=f"Physical Degradation Onset (h={fault_onset_hour})")
    ax1.axvline(first_alarm_hour, color="#ea580c", linestyle="-.", linewidth=1.5, label=f"First AI Warning (h={first_alarm_hour})")
    ax1.set_yscale("log")
    ax1.set_ylabel("Reconstruction MSE (log)")
    ax1.set_title("Semi-Supervised Autoencoder Anomaly Detection (Trained Only on Healthy Baseline)", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.grid(alpha=0.25)

    ax2.plot(hours, scores["iforest_anomaly_score"], color="#7c3aed", linewidth=1.4, label="Isolation Forest Anomaly Score")
    ax2.axhline(0.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Decision Boundary (0.0)")
    ax2.axvline(fault_onset_hour, color="#475569", linestyle=":", linewidth=1.3)
    ax2.fill_between(
        hours,
        scores["iforest_anomaly_score"],
        0.0,
        where=scores["iforest_anomaly_score"] > 0.0,
        color="#fca5a5",
        alpha=0.45,
        label="Detected Anomalous Operating Region",
    )
    ax2.set_xlabel("Operating Time (Hours)")
    ax2.set_ylabel("Anomaly Score")
    ax2.set_title("Multivariate Isolation Forest Confirmation", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_health_and_rul(hours, meta, scores, rul_est, fault_onset_hour: int, out_path: Path) -> None:
    """Plot Health Index degradation curve, bearing temperature, and RUL tracking."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 6.8), sharex=True, dpi=160)

    ax1.plot(hours, scores["health_index"], color="#0284c7", linewidth=2.0, label="Composite Bearing Health Index (%)")
    ax1.axhline(20.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Critical Maintenance Limit (20%)")
    ax1.axvline(fault_onset_hour, color="#475569", linestyle=":", linewidth=1.3, label=f"Degradation Onset (h={fault_onset_hour})")
    ax1.set_ylabel("Health Index (%)")
    ax1.set_ylim(-5, 108)
    ax1.set_title("Equipment Health Index & Thermal Trend Across Run-to-Failure Lifecycle", fontweight="bold")
    ax1.grid(alpha=0.25)

    ax1_t = ax1.twinx()
    ax1_t.plot(hours, meta["temperature_c"], color="#f97316", alpha=0.65, linewidth=1.2, label="Bearing Housing Temp (°C)")
    ax1_t.set_ylabel("Temperature (°C)", color="#c2410c")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_t.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center left", fontsize=8.5, framealpha=0.92)

    valid = ~np.isnan(rul_est)
    ax2.plot(hours[fault_onset_hour:], meta["true_rul_hours"].iloc[fault_onset_hour:], color="#0f172a", linestyle="--", linewidth=1.5, label="Actual Remaining Useful Life (h)")
    ax2.plot(hours[valid], rul_est[valid], color="#16a34a", linewidth=2.0, label="AI Estimated RUL (h)")
    ax2.axvspan(210, 260, color="#fef08a", alpha=0.35, label="Recommended Planned Maintenance Window")
    ax2.set_xlabel("Operating Time (Hours)")
    ax2.set_ylabel("Remaining Useful Life (Hours)")
    ax2.set_title("Remaining Useful Life (RUL) Estimation for Planned Shutdown Scheduling", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    """Run lifecycle simulation, train baseline pipeline, export metrics and plots."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    config = BearingConfig()
    fault_onset_hour = 160
    train_end_hour = 110

    windows, meta = simulate_lifecycle_run(
        config=config,
        total_hours=300,
        fault_onset_hour=fault_onset_hour,
        base_rpm=1500.0,
        seed=42,
    )
    features = build_feature_matrix(windows, meta, config)

    pipeline = BearingAnomalyPipeline(random_state=42, sigma_multiplier=3.5)
    pipeline.fit_baseline(features.iloc[:train_end_hour])
    scores = pipeline.score(features)

    # Evaluate strictly on unseen test segment (hours 110..299)
    test_meta = meta.iloc[train_end_hour:]
    test_scores = scores.iloc[train_end_hour:]
    y_true = test_meta["is_fault"].to_numpy()
    y_pred = test_scores["combined_alarm"].to_numpy()

    auc = float(roc_auc_score(y_true, test_scores["reconstruction_mse"]))
    precision = float(precision_score(y_true, y_pred))
    recall = float(recall_score(y_true, y_pred))

    healthy_test = test_scores[test_meta["is_fault"] == 0]
    false_positive_rate = float(healthy_test["combined_alarm"].mean())

    fault_alarms = test_meta.loc[
        (test_meta["is_fault"] == 1) & (test_scores["combined_alarm"] == 1), "hour"
    ]
    first_alarm_hour = int(fault_alarms.iloc[0]) if len(fault_alarms) > 0 else -1
    lead_time_hours = (len(meta) - 1) - first_alarm_hour if first_alarm_hour >= 0 else 0

    hours = meta["hour"].to_numpy()
    rul_est = estimate_rul_series(hours, scores["health_index"].to_numpy())

    _plot_time_and_fft(config, ASSETS_DIR / "01_time_vs_fft_spectrum.png")
    _plot_anomaly_detection(
        hours, scores, fault_onset_hour, first_alarm_hour, ASSETS_DIR / "02_anomaly_detection_threshold.png"
    )
    _plot_health_and_rul(
        hours, meta, scores, rul_est, fault_onset_hour, ASSETS_DIR / "03_health_index_and_rul.png"
    )

    metrics = {
        "total_operating_hours": int(len(meta)),
        "healthy_baseline_train_hours": train_end_hour,
        "fault_onset_hour": fault_onset_hour,
        "first_ai_alarm_hour": first_alarm_hour,
        "early_warning_lead_time_hours": lead_time_hours,
        "roc_auc": round(auc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "unseen_healthy_false_positive_rate": round(false_positive_rate, 4),
        "char_freqs_at_1500rpm": {
            k: round(v, 2) for k, v in config.characteristic_frequencies(1500.0).items()
        },
    }
    (ASSETS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
