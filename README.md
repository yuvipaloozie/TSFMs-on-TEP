# TSFMs on TEP

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%2012.6-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset: Braatz TEP](https://img.shields.io/badge/Dataset-Braatz%20TEP-2E6F5E)](https://github.com/camaramm/tennessee-eastman-profBraatz)
[![License: MIT](https://img.shields.io/badge/License-MIT-4A5568.svg)](#license)

**Zero-shot Time Series Foundation Models win steady-state forecasting on a chemical plant, then miss a major feed-loss trip.**

On the Tennessee Eastman Process (TEP), `Amazon Chronos-3` ranks first out of 11 models on normal closed-loop forecasting (`0.8672` RMSE), yet collapses to `0.296` F1 on `IDV(6)` (A-feed loss). Because a zero-shot forecaster quickly treats a sustained fault as the new baseline, its residuals vanish within a few steps.

This repo benchmarks five open-weight TSFMs (`Chronos-3`, `Timestral-209M`, `TimesFM 2.5`, `IBM TTM-R2`, `TiRex`) against classical, deep learning, and physics-informed baselines, then tests what actually fixes them: normal-trained adapters, joint multivariate context, PID valve covariates, and Chronos-3 text steering.

## Notebooks

| Notebook | Focus | Launch |
|---|---|---|
| [`01_tep_tsfm_vs_baselines_benchmark.ipynb`](notebooks/01_tep_tsfm_vs_baselines_benchmark.ipynb) | 11-model shootout across forecasting, binary fault detection, and multiclass fault diagnosis | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yuvipaloozie/TSFMs-on-TEP/blob/main/notebooks/01_tep_tsfm_vs_baselines_benchmark.ipynb) |
| [`02_chronos3_text_steering_and_multivariate.ipynb`](notebooks/02_chronos3_text_steering_and_multivariate.ipynb) | `Chronos-3` joint multivariate (`8 XMEAS`), `11 XMV` valve covariates, and `Qwen3-Embedding` text steering | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yuvipaloozie/TSFMs-on-TEP/blob/main/notebooks/02_chronos3_text_steering_and_multivariate.ipynb) |

All experiments use the Braatz TEP dataset (`d00.dat` to `d15_te.dat`, 3-minute sampling, context `L = 128`, horizon `H = 32`, 8 coupled sensors) with scalers fit strictly on normal training data (`d00.dat`).

## 1. Forecasting vs. fault detection

| Model | Normal RMSE | R2 | 80% PICP | Binary Fault F1 | IDV(6) F1 | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Chronos-3 (Zero-Shot) | **0.8672** | **0.6104** | 77.9% | 0.654 | 0.296 | 32.6 |
| Chronos-3 + Plant Adapter | 0.8961 | 0.5840 | 76.4% | **0.953** | **0.999** | 33.1 |
| PINN-PlantNet | 1.0795 | 0.3964 | 81.2% | 0.941 | 0.999 | 0.07 |
| Timestral-209M (Zero-Shot) | 1.1180 | 0.3526 | 74.1% | 0.601 | 0.226 | 7.7 |
| IBM TTM-R2 (Fine-Tuned) | 1.1307 | 0.3378 | n/a | 0.918 | 0.991 | 0.39 |
| Tuned LSTM | 1.2164 | 0.2336 | n/a | 0.948 | 0.999 | 0.14 |
| TimesFM 2.5 (Zero-Shot) | 1.2184 | 0.2310 | 71.5% | 0.629 | 0.289 | 1391.0 |
| Gaussian HMM | n/a | n/a | n/a | 0.952 | 0.999 | 0.21 |

Pairing frozen Chronos-3 forecasts with a small normal-trained plant adapter lifts `IDV(6)` F1 from `0.296` to `0.999` while keeping top-tier forecast accuracy.

![Forecast leaderboard and horizon decay](results/03_forecast_leaderboard_and_horizon_decay.png)
![Fault detection ROC, PR, and F1](results/04_fault_detection_roc_pr_and_f1.png)

## 2. Chronos-3 multivariate, valve covariates, and text steering

| Condition (`amazon/chronos-3-small`, `TEST_NORM`) | RMSE | MAE | R2 | 80% PICP | Latency (ms) |
|---|---:|---:|---:|---:|---:|
| Univariate (No Text) | 0.8644 | 0.6667 | 0.5198 | 79.56% | 32.62 |
| Joint Multivariate (`8 XMEAS`) | **0.8625** | **0.6504** | **0.5219** | 79.28% | 44.58 |
| Joint Multivariate + `11 XMV` Valves | 0.9454 | 0.7225 | 0.4255 | 75.64% | 88.62 |
| Text: Closed-Loop PID Context | 1.1378 | 0.8898 | 0.1680 | 63.24% | 90.88 |
| Text: PID Setpoint Waypoint (`0.0`) | 1.1219 | 0.8784 | 0.1910 | 75.19% | 47.48 |
| Text: Wrong-Domain Placebo (Upward Surge) | 1.1511 | 0.8990 | 0.1483 | 81.10% | 39.32 |

- **Joint multivariate (`8 XMEAS`)** trims MAE by 2.4% (`0.6667` to `0.6504`), helping coupled feed and temperature channels.
- **11 past-only `XMV` valves hurt (+9.6% RMSE):** closed-loop PID valve chatter without future moves dilutes attention on the pressure loop (+21% to +24% RMSE).
- **Steady-state text hurts (~+30% RMSE):** Chronos-3's text path responds to direction (`PID Waypoint` beats the `Upward Surge` placebo), but carries a heavy penalty on stationary process noise.
- **Fault-onset operator logs act as a soft prior:** at `t = 160` on `IDV(6)` (zero post-fault steps visible), an alarm statement shifts `A_Feed` downward immediately (`-1.93%` focus RMSE) without modeling a full trip.

![Chronos-3 text steering and multivariate results](results/chronos3_text_and_multivariate.png)

## Quick start

Both notebooks auto-download the Braatz TEP `.dat` files if missing and run on a single 8 GB GPU (tested on an NVIDIA RTX 3060 Ti).

```bash
pip install torch numpy pandas scikit-learn matplotlib statsmodels hmmlearn
pip install chronos-forecasting timesfm tsfm-public timestral
```

## License

MIT
