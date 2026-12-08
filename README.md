# TSFMs on TEP

Benchmarking open-weight Time Series Foundation Models (TSFMs) against classical, deep learning, and physics-informed baselines on the Tennessee Eastman Process (TEP).

## Overview

Industrial control loops behave differently from retail, energy, or web traffic series. Closed-loop PID controllers actively reject disturbances and hold process variables near setpoint, while sustained faults can look like a new steady state if a model adapts too quickly to recent history.

This repository starts with two self-contained, executed GPU notebooks on the Prof. Richard Braatz Tennessee Eastman Process dataset (`d00.dat` through `d15_te.dat`, 3-minute sampling, context `L = 128`, horizon `H = 32`, 8 coupled process variables):

1. **[`notebooks/01_tep_tsfm_vs_baselines_benchmark.ipynb`](notebooks/01_tep_tsfm_vs_baselines_benchmark.ipynb)**: 11-model benchmark comparing five open-weight TSFMs (`Amazon Chronos-3`, `Mistral Timestral-209M`, `Google TimesFM 2.5`, `IBM Granite TTM-R2`, `NX-AI TiRex`), two domain-adapted TSFMs (`IBM TTM-R2 Fine-Tuned`, `Chronos-3 + Plant Adapter`), three tuned baselines (`ARIMA`, `LSTM`, `Gaussian HMM`), and a physics-informed `PINN-PlantNet` across steady-state forecasting, binary fault detection, and multiclass fault diagnosis.
2. **[`notebooks/02_chronos3_text_steering_and_multivariate.ipynb`](notebooks/02_chronos3_text_steering_and_multivariate.ipynb)**: Focused study on `amazon/chronos-3-small` testing joint multivariate forecasting (`8 XMEAS`), manipulated PID valve covariates (`11 XMV`), steady-state text conditioning (`ForecastTexts` via `Qwen/Qwen3-Embedding-0.6B`), and operator-log event steering at fault onset (`IDV(6)` and `IDV(4)`).

## Key findings

### 1. Forecasting vs. fault detection (Notebook 1)

| Model | Test RMSE (normal) | R2 | 80% PICP | Binary Fault F1 | IDV(6) Feed Loss F1 | Latency (ms/win) |
|---|---:|---:|---:|---:|---:|---:|
| Chronos-3 (Zero-Shot) | **0.8672** | **0.6104** | 77.9% | 0.654 | 0.296 | 32.6 |
| Chronos-3 + Plant Adapter | 0.8961 | 0.5840 | 76.4% | **0.953** | **0.999** | 33.1 |
| PINN-PlantNet | 1.0795 | 0.3964 | 81.2% | 0.941 | 0.999 | 0.07 |
| Timestral-209M (Zero-Shot) | 1.1180 | 0.3526 | 74.1% | 0.601 | 0.226 | 7.7 |
| IBM TTM-R2 (Fine-Tuned) | 1.1307 | 0.3378 | — | 0.918 | 0.991 | 0.39 |
| Tuned LSTM | 1.2164 | 0.2336 | — | 0.948 | 0.999 | 0.14 |
| TimesFM 2.5 (Zero-Shot) | 1.2184 | 0.2310 | 71.5% | 0.629 | 0.289 | 1391.0 |
| Gaussian HMM | — | — | — | 0.952 | 0.999 | 0.21 |

Zero-shot TSFMs lead on normal steady-state forecasting, yet underperform on sustained step faults such as `IDV(6)` (A-feed loss). Because a zero-shot forecaster quickly treats the post-fault level as the new baseline, forecast residuals collapse within a few steps. Pairing frozen Chronos-3 forecasts with a lightweight normal-trained plant adapter closes that gap (`IDV(6)` F1 jumps from `0.296` to `0.999`) while keeping forecasting accuracy near the top.

![Forecast leaderboard and horizon decay](results/03_forecast_leaderboard_and_horizon_decay.png)
![Fault detection ROC, PR, and F1](results/04_fault_detection_roc_pr_and_f1.png)

### 2. Chronos-3 multivariate coupling, valve covariates, and text steering (Notebook 2)

| Condition (`amazon/chronos-3-small`, `TEST_NORM`) | RMSE | MAE | R2 | 80% PICP | Latency (ms/win) |
|---|---:|---:|---:|---:|---:|
| 1A. Univariate (No Text) | 0.8644 | 0.6667 | 0.5198 | 79.56% | 32.62 |
| 1B. Joint Multivariate (`8 XMEAS`) | **0.8625** | **0.6504** | **0.5219** | 79.28% | 44.58 |
| 1C. Joint Multivariate + `11 XMV` Valves | 0.9454 | 0.7225 | 0.4255 | 75.64% | 88.62 |
| 2B. Text: Closed-Loop PID Context | 1.1378 | 0.8898 | 0.1680 | 63.24% | 90.88 |
| 2C. Text: PID Setpoint Waypoint | 1.1219 | 0.8784 | 0.1910 | 75.19% | 47.48 |
| 2D. Text: Wrong-Domain Placebo (Upward Surge) | 1.1511 | 0.8990 | 0.1483 | 81.10% | 39.32 |

- **Joint multivariate (`8 XMEAS`) helps modestly**: MAE drops by 2.4% (`0.6667` to `0.6504`), with the clearest gains on coupled feed and temperature channels (`A_Feed`, `Total_Feed`, `Reactor_Temp`, `Cool_Water_Temp`).
- **Passing 11 past-only `XMV` valves degrades accuracy (+9.6% RMSE)**: Under tight closed-loop PID control, valve positions reflect high-frequency corrective chatter. Feeding 11 past-only valves without future valve moves dilutes cross-variate attention on the pressure loop (`Reactor_Press`, `Sep_Press`, `Stripper_Press` degrade by +21% to +24%).
- **Steady-state text conditioning hurts on stationary plant data**: Engaging Chronos-3's text path (`Qwen/Qwen3-Embedding-0.6B`) adds roughly +30% RMSE across all steady-state prompts, though setpoint-aware text (`1.1219`) still outperforms the upward-surge placebo (`1.1511`).
- **Operator-log steering at fault onset**: At `t = 160` on `IDV(6)` (zero post-fault steps visible), an operator alarm statement nudges `A_Feed` downward immediately and trims focus-sensor RMSE by `1.93%` (`6.1193` to `6.0015`). It acts as a soft directional prior rather than a hard physical trip model.

![Chronos-3 text steering and multivariate results](results/chronos3_text_and_multivariate.png)

## Reproducibility

Both notebooks download the Braatz TEP `.dat` files automatically if they are not already present in `data/tep_raw/`, fit all scalers strictly on `d00.dat` (`TRAIN_NORM`), and run on a single consumer GPU (tested on an NVIDIA RTX 3060 Ti 8 GB with Python 3.12 and PyTorch CUDA 12.6).

```bash
pip install torch numpy pandas scikit-learn matplotlib statsmodels hmmlearn
pip install chronos-forecasting timesfm tsfm-public timestral
```

## License

MIT
