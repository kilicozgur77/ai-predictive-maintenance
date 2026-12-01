"""FFT spectral analysis and condition-monitoring feature extraction."""

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from src.telemetry import BearingConfig


def compute_fft_spectrum(
    signal: np.ndarray, sample_rate_hz: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute single-sided Hann-windowed FFT amplitude spectrum."""
    n = len(signal)
    window = np.hanning(n)
    windowed = (signal - np.mean(signal)) * window
    # Compensate for Hann window coherent gain (0.5)
    fft_vals = np.fft.rfft(windowed)
    amplitudes = (2.0 / np.sum(window)) * np.abs(fft_vals)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate_hz)
    return freqs, amplitudes


def _band_peak_amplitude(
    freqs: np.ndarray, amplitudes: np.ndarray, center_hz: float, tolerance_hz: float = 8.0
) -> float:
    """Return maximum FFT amplitude within +/- tolerance_hz around center_hz."""
    mask = (freqs >= max(0.0, center_hz - tolerance_hz)) & (
        freqs <= center_hz + tolerance_hz
    )
    if not np.any(mask):
        return 0.0
    return float(np.max(amplitudes[mask]))


def extract_vibration_features(
    signal: np.ndarray,
    config: BearingConfig,
    rpm: float,
) -> dict[str, float]:
    """Extract time-domain and frequency-domain health indicators from one window."""
    freqs, amps = compute_fft_spectrum(signal, config.sample_rate_hz)
    char_freqs = config.characteristic_frequencies(rpm)

    rms = float(np.sqrt(np.mean(signal ** 2)))
    peak = float(np.max(np.abs(signal)))
    crest_factor = peak / rms if rms > 1e-9 else 0.0
    kurt = float(kurtosis(signal, fisher=False))
    skw = float(skew(signal))

    shaft_amp = _band_peak_amplitude(freqs, amps, char_freqs["shaft_hz"], tolerance_hz=4.0)
    bpfo_amp = _band_peak_amplitude(freqs, amps, char_freqs["bpfo_hz"], tolerance_hz=8.0)
    bpfo_2x_amp = _band_peak_amplitude(
        freqs, amps, 2.0 * char_freqs["bpfo_hz"], tolerance_hz=10.0
    )
    bpfi_amp = _band_peak_amplitude(freqs, amps, char_freqs["bpfi_hz"], tolerance_hz=8.0)

    high_freq_mask = freqs >= 700.0
    high_freq_energy = float(np.sqrt(np.mean(amps[high_freq_mask] ** 2))) if np.any(high_freq_mask) else 0.0

    amp_sum = float(np.sum(amps)) + 1e-12
    spectral_centroid = float(np.sum(freqs * amps) / amp_sum)

    return {
        "rms_g": rms,
        "peak_g": peak,
        "crest_factor": crest_factor,
        "kurtosis": kurt,
        "skewness": skw,
        "shaft_1x_amp": shaft_amp,
        "bpfo_1x_amp": bpfo_amp,
        "bpfo_2x_amp": bpfo_2x_amp,
        "bpfi_1x_amp": bpfi_amp,
        "high_freq_energy": high_freq_energy,
        "spectral_centroid_hz": spectral_centroid,
    }


def build_feature_matrix(
    windows: list[np.ndarray],
    metadata: pd.DataFrame,
    config: BearingConfig,
) -> pd.DataFrame:
    """Combine extracted vibration features with temperature and current telemetry."""
    rows = []
    for sig, rpm in zip(windows, metadata["rpm"].to_numpy()):
        rows.append(extract_vibration_features(sig, config, float(rpm)))

    feat_df = pd.DataFrame(rows)
    feat_df["temperature_c"] = metadata["temperature_c"].to_numpy()
    feat_df["current_a"] = metadata["current_a"].to_numpy()
    return feat_df
