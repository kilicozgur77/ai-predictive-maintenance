"""Physical bearing and drivetrain vibration telemetry simulator."""

from dataclasses import dataclass
import math
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BearingConfig:
    """Geometric and operating parameters of a rolling-element bearing."""

    num_balls: int = 9
    ball_diameter_mm: float = 12.0
    pitch_diameter_mm: float = 52.0
    contact_angle_deg: float = 15.0
    sample_rate_hz: float = 4096.0
    window_duration_s: float = 0.5

    def characteristic_frequencies(self, rpm: float) -> dict[str, float]:
        """Return shaft, BPFO, and BPFI frequencies in Hz for a given RPM."""
        shaft_hz = rpm / 60.0
        ratio = (self.ball_diameter_mm / self.pitch_diameter_mm) * math.cos(
            math.radians(self.contact_angle_deg)
        )
        bpfo_hz = 0.5 * self.num_balls * shaft_hz * (1.0 - ratio)
        bpfi_hz = 0.5 * self.num_balls * shaft_hz * (1.0 + ratio)
        return {"shaft_hz": shaft_hz, "bpfo_hz": bpfo_hz, "bpfi_hz": bpfi_hz}


def simulate_vibration_window(
    config: BearingConfig,
    rpm: float = 1500.0,
    fault_severity: float = 0.0,
    noise_std: float = 0.12,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic time-domain vibration signal (acceleration in g).

    Args:
        config: Bearing geometry and sampling configuration.
        rpm: Rotational speed of the drive shaft in revolutions per minute.
        fault_severity: Outer-race defect progression in [0.0, 1.0].
        noise_std: Standard deviation of broadband measurement noise.
        rng: Optional NumPy random generator for reproducibility.

    Returns:
        Tuple of (time_s, acceleration_g) arrays.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n_samples = int(config.sample_rate_hz * config.window_duration_s)
    t = np.arange(n_samples) / config.sample_rate_hz
    freqs = config.characteristic_frequencies(rpm)
    f_r = freqs["shaft_hz"]
    f_bpfo = freqs["bpfo_hz"]

    # Healthy baseline: shaft imbalance (1x, 2x) + subtle structural resonance
    signal = (
        0.28 * np.sin(2.0 * np.pi * f_r * t)
        + 0.12 * np.sin(2.0 * np.pi * (2.0 * f_r) * t + 0.4)
        + 0.06 * np.sin(2.0 * np.pi * 420.0 * t)
    )

    # Outer-race spalling produces periodic impulses at BPFO plus sidebands/harmonics
    severity = float(np.clip(fault_severity, 0.0, 1.0))
    if severity > 0.0:
        impulse_amp = 1.65 * (severity ** 1.35)
        bpfo_carrier = 0.55 * (
            np.sin(2.0 * np.pi * f_bpfo * t)
            + 0.65 * np.sin(2.0 * np.pi * (2.0 * f_bpfo) * t + 0.25)
            + 0.40 * np.sin(2.0 * np.pi * (3.0 * f_bpfo) * t + 0.7)
        )
        # Sharp periodic impact bursts modulated at structural bearing resonance (980 Hz)
        phase = (t * f_bpfo) % 1.0
        impact_envelope = np.exp(-38.0 * phase)
        resonance_burst = impact_envelope * np.sin(2.0 * np.pi * 980.0 * t)
        signal = signal + impulse_amp * (bpfo_carrier + 0.85 * resonance_burst)

    signal = signal + rng.normal(0.0, noise_std, size=n_samples)
    return t, signal


def simulate_lifecycle_run(
    config: BearingConfig,
    total_hours: int = 300,
    fault_onset_hour: int = 160,
    base_rpm: float = 1500.0,
    seed: int = 42,
) -> tuple[list[np.ndarray], pd.DataFrame]:
    """Simulate a full run-to-failure bearing lifecycle across operating hours.

    Returns:
        Tuple of (vibration_windows, metadata_dataframe).
    """
    rng = np.random.default_rng(seed)
    windows: list[np.ndarray] = []
    records: list[dict[str, float | int]] = []

    for hour in range(total_hours):
        rpm = base_rpm + float(rng.normal(0.0, 12.0))
        if hour < fault_onset_hour:
            severity = 0.0
            is_fault = 0
        else:
            progress = (hour - fault_onset_hour) / max(1, total_hours - fault_onset_hour - 1)
            severity = float(np.clip(0.08 + 0.92 * (progress ** 1.65), 0.0, 1.0))
            is_fault = 1

        _, signal = simulate_vibration_window(
            config=config,
            rpm=rpm,
            fault_severity=severity,
            noise_std=0.12,
            rng=rng,
        )
        windows.append(signal)

        temp_c = 46.5 + 22.0 * (severity ** 1.2) + float(rng.normal(0.0, 0.7))
        current_a = 14.2 + 3.4 * (severity ** 1.4) + float(rng.normal(0.0, 0.15))
        rul_hours = max(0, (total_hours - 1) - hour)

        records.append(
            {
                "hour": hour,
                "rpm": rpm,
                "temperature_c": temp_c,
                "current_a": current_a,
                "true_severity": severity,
                "is_fault": is_fault,
                "true_rul_hours": rul_hours,
            }
        )

    return windows, pd.DataFrame(records)
