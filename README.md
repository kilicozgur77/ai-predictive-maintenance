# Industrial AI — Rotating Machinery Predictive Maintenance

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![SciPy FFT](https://img.shields.io/badge/SciPy-FFT%20%26%20Statistics-8CAAE6?style=flat-square&logo=scipy&logoColor=white)](https://scipy.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Pytest-3%2F3%20Passing-16a34a?style=flat-square&logo=pytest&logoColor=white)](#verification--tests)

> **Author:** [Dipl.-Ing. (TU) Özgür Kılıç](https://github.com/kilicozgur77) — Senior Mechanical Engineer | Industrial AI & Predictive Maintenance  
> **Credentials Applied:** TU Dresden (*ML in der Produktion* 40h & *Deep Learning für sequentielle Prozessdaten* 21h) · University of Freiburg (*Foundations of Deep Learning II* 12h) · Google ML Specialization

---

## Engineering Motivation & Business Value

In industrial plants (machine tools, pneumatic conveying blowers, drive trains, and PVD/CVD vacuum pumps), **unplanned bearing failures cause costly line stoppages and secondary spindle damage**. However, real manufacturing lines rarely possess large volumes of labeled failure data.

This project implements a **Semi-Supervised Industrial AI Condition Monitoring Pipeline** that:
1. Trains **exclusively on healthy baseline operating data** (no expensive failure labels required),
2. Combines **physical bearing kinematics (BPFO/BPFI)** and **Hann-windowed FFT spectral features** with a **Bottleneck Neural Autoencoder** and **Multivariate Isolation Forest**,
3. Converts anomaly intensity into a **Composite Health Index (0–100%)** and **Remaining Useful Life (RUL)** countdown to schedule planned maintenance *before* catastrophic breakdown.

---

## System Architecture

```mermaid
flowchart LR
    A["Vibration + Temp + Current<br/>(4,096 Hz Telemetry)"] --> B["Signal Processing<br/>(Hann FFT, RMS, Kurtosis, BPFO/BPFI)"]
    B --> C["Healthy Baseline Calibration<br/>(StandardScaler on h=0..109)"]
    C --> D["MLP Autoencoder<br/>(13 -> 10 -> 4 -> 10 -> 13)"]
    C --> E["Isolation Forest<br/>(150 Estimators)"]
    D --> F["Health Index & RUL Estimator<br/>(Planned Maintenance Alert)"]
    E --> F
```

| Module | Responsibility |
| :--- | :--- |
| [`src/telemetry.py`](src/telemetry.py) | Bearing kinematic frequency calculator (`1x Shaft`, `BPFO`, `BPFI`) and 300-hour run-to-failure vibration/thermal/current simulator |
| [`src/signal_processing.py`](src/signal_processing.py) | Single-sided Hann-windowed FFT spectrum & 13 condition-monitoring features (RMS, Peak, Crest Factor, Kurtosis, Skewness, Spectral Centroid, High-Freq Energy, Bearing Bands) |
| [`src/models.py`](src/models.py) | Semi-supervised `BearingAnomalyPipeline` (Bottleneck `MLPRegressor` Autoencoder + `IsolationForest` + calibrated $3.5\sigma$ threshold) and rolling-slope RUL estimator |
| [`generate_report.py`](generate_report.py) | Reproducible end-to-end training, strict unseen-segment evaluation, `assets/metrics.json` export, and chart generation |
| [`app.py`](app.py) | Interactive Streamlit condition monitoring dashboard for live RPM, fault severity, and noise simulation |
| [`tests/test_pipeline.py`](tests/test_pipeline.py) | Automated unit tests covering bearing kinematics, FFT peak recovery, and false-positive/recall bounds |

---

## Visual Diagnostics & Verified Results

### 1. Time-Domain vs. FFT Spectral Signature
Outer-race spalling excites periodic impacts at the **Ball Pass Frequency Outer (`BPFO = 87.42 Hz` at 1,500 RPM)** and its `2x BPFO (174.84 Hz)` harmonic, which are cleanly isolated in the FFT spectrum:

![Time Domain vs FFT Spectrum](assets/01_time_vs_fft_spectrum.png)

### 2. Semi-Supervised Anomaly Detection Across 300-Hour Lifecycle
Calibrated **solely on healthy hours `0–109`**, the Autoencoder reconstruction MSE immediately crosses the $3.5\sigma$ threshold at the exact physical fault onset (`hour 160`) and is corroborated by the multivariate Isolation Forest:

![Anomaly Detection Threshold](assets/02_anomaly_detection_threshold.png)

### 3. Health Index Decay & Remaining Useful Life (RUL) Window
Log-scaled reconstruction excess produces a smooth Health Index curve (`100%` $\rightarrow$ `<20%`), guiding maintenance scheduling within the `h = 210–260` intervention window before end-of-life (`h = 299`):

![Health Index and RUL](assets/03_health_index_and_rul.png)

### Quantitative Evaluation (`assets/metrics.json`, Unseen Segment `h = 110–299`)

| Metric | Observed Result |
| :--- | :---: |
| **ROC-AUC (Autoencoder Reconstruction MSE)** | **1.0000** |
| **Precision (Combined AI Alarm)** | **99.29%** |
| **Recall (Fault Detection Rate)** | **100.00%** |
| **Unseen Healthy False Positive Rate (`h = 110–159`)** | **2.00%** |
| **First AI Warning vs. Fault Onset (`h = 160`)** | **`h = 160` (0h delay)** |
| **Early Warning Lead Time Before End-of-Life** | **139 Hours** |

---

## Quickstart & Verification

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Run automated unit tests (3/3 tests)
pytest -v

# 3. Reproduce metrics and diagnostic charts
python generate_report.py

# 4. Launch interactive Streamlit dashboard
streamlit run app.py
```

---

## Industrial Standards Alignment
* **Vibration & Condition Monitoring:** Conceptually aligned with **DIN ISO 13373** (Condition Monitoring and Diagnostics of Machines) and **ISO 10816 / ISO 20816** broadband vibration severity principles.
* **Machinery Safety Context:** Designed as non-intrusive advisory condition telemetry supporting preventive maintenance alongside **EU Machinery Directive 2006/42/EC** and **EN ISO 12100** risk mitigation.
