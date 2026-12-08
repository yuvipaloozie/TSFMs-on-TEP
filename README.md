# TSFMs on TEP

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Chronos-3](https://img.shields.io/badge/Chronos--3-FF9900?style=for-the-badge&logo=amazon&logoColor=white)
![Timestral-209M](https://img.shields.io/badge/Timestral--209M-F24E1E?style=for-the-badge)
![TimesFM 2.5](https://img.shields.io/badge/TimesFM%202.5-4285F4?style=for-the-badge&logo=google&logoColor=white)
![Granite TTM-R2](https://img.shields.io/badge/Granite%20TTM--R2-052FAD?style=for-the-badge)
![TiRex](https://img.shields.io/badge/TiRex-111827?style=for-the-badge)
![PINN-PlantNet](https://img.shields.io/badge/PINN--PlantNet-2E6F5E?style=for-the-badge)
![LSTM | HMM | ARIMA](https://img.shields.io/badge/LSTM%20%7C%20HMM%20%7C%20ARIMA-4A5568?style=for-the-badge)
![Braatz TEP](https://img.shields.io/badge/Dataset-Braatz%20TEP-2C6E8F?style=for-the-badge)

Time series modeling in industry has historically meant fitting a dedicated model for every sensor, loop, or unit from scratch. Time Series Foundation Models (TSFMs) take the opposite approach: pretrained on billions of time points across energy, weather, web traffic, and retail, models like Chronos-3, TimesFM 2.5, Timestral-209M, Granite TTM-R2, and TiRex generate zero-shot forecasts on unseen series with no task-specific training.

Industrial process data is a different regime. Closed-loop PID controllers actively reject disturbances and pin sensors near setpoint, while sustained faults can look like a new steady state if a model adapts too quickly. This repo tests five open-weight TSFMs against classical (`ARIMA`, `Gaussian HMM`), deep learning (`LSTM`), and physics-informed (`PINN-PlantNet`) baselines on the Tennessee Eastman Process (TEP), then probes whether multivariate coupling, PID valve covariates, text steering, or lightweight normal-trained adapters close the gap.

## Notebooks

| Notebook | What it tests | Launch |
|---|---|---|
| [`01_tep_tsfm_vs_baselines_benchmark.ipynb`](notebooks/01_tep_tsfm_vs_baselines_benchmark.ipynb) | 11-model benchmark across normal forecasting, binary fault detection, and multiclass fault diagnosis | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yuvipaloozie/TSFMs-on-TEP/blob/main/notebooks/01_tep_tsfm_vs_baselines_benchmark.ipynb) |
| [`02_chronos3_text_steering_and_multivariate.ipynb`](notebooks/02_chronos3_text_steering_and_multivariate.ipynb) | `Chronos-3` joint multivariate (`8 XMEAS`), `11 XMV` valve covariates, and `Qwen3-Embedding` text steering | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yuvipaloozie/TSFMs-on-TEP/blob/main/notebooks/02_chronos3_text_steering_and_multivariate.ipynb) |
| [`03_chronos3_text_steering_depth_study.ipynb`](notebooks/03_chronos3_text_steering_depth_study.ipynb) | 6-level text-steering depth ladder (`L0` to `L5`) and mechanism isolation (`semantics` vs. `value_hints` vs. `bounds`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yuvipaloozie/TSFMs-on-TEP/blob/main/notebooks/03_chronos3_text_steering_depth_study.ipynb) |

All experiments run on the Prof. Richard Braatz TEP dataset (`d00.dat` to `d15_te.dat`, 3-minute sampling, context `L = 128`, horizon `H = 32`, 8 coupled sensors) with scalers fit strictly on normal training data (`d00.dat`).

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

Zero-shot TSFMs lead on steady-state forecasting, yet collapse on sustained step faults like `IDV(6)` (A-feed loss) because they quickly treat the faulted level as the new baseline. Pairing frozen Chronos-3 forecasts with a small normal-trained plant adapter lifts `IDV(6)` F1 from `0.296` to `0.999` while keeping top-tier forecast accuracy.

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

- **Joint multivariate (`8 XMEAS`)** trims MAE by 2.4% (`0.6667` to `0.6504`), improving coupled feed and temperature channels.
- **11 past-only `XMV` valves hurt (+9.6% RMSE):** closed-loop PID valve chatter without future moves dilutes attention on the pressure loop (+21% to +24% RMSE).
- **Steady-state text hurts (~+30% RMSE):** Chronos-3 responds to text direction (`PID Waypoint` beats the `Upward Surge` placebo), but engaging the text path carries a heavy penalty on stationary process noise.
- **Fault-onset operator logs act as a soft prior:** at `t = 160` on `IDV(6)` (zero post-fault steps visible), an alarm statement shifts `A_Feed` downward right away (`-1.93%` focus RMSE) without modeling a full trip.

![Chronos-3 text steering and multivariate results](results/chronos3_text_and_multivariate.png)

## 3. Chronos-3 text-steering depth & mechanism isolation (Notebook 3)

| Mechanism (`IDV(6)` A-Feed Loss at `t = 160`, 0 post-fault steps seen) | RMSE | Mean Forecast (z) | Shift vs. Baseline |
|---|---:|---:|---:|
| 0. No Text (Baseline) | 8.9407 | +0.139 | 0.000 |
| 1. Pure Semantics Only (`Qwen3-Embedding` prose) | 8.6637 | -0.138 | -0.277 |
| 2. Semantics + `value_hints` (scale anchor, no clipping) | **1.8116** | **-6.994** | **-7.133** |
| 3. Semantics + Hard Physical Bounds (`floor`/`ceiling`) | **0.4982** | **-8.305** | **-8.444** |

Pure English prose barely moves an industrial forecast (`-0.28` sigma on an `-8.8` sigma trip). Adding numeric `value_hints` without any clipping shifts the forecast `-7.13` sigma (`-79.7%` RMSE), while slow drift (`IDV(13)`) drops `-14.9%` to `-19.2%` RMSE from directional text alone. On normal steady-state loops, every text depth level hurts accuracy (`+8%` to `+33%` RMSE).

## Interactive Web App (TEP Forecast Bench)

The repo also includes a live web workbench (`backend/` + `frontend/`) built with FastAPI, WebSockets, React, TypeScript, and Tailwind:

- **Live Process Flowsheet (PFD):** Interactive CAD-style TEP flowsheet (Reactor, Condenser, Separator, Stripper, Compressor) streaming real-time 32-step forecasts and P10-P90 intervals from `Chronos-3 (Zero-Shot)`, `Chronos-3 + Plant Adapter`, `IBM TTM-R2 (Fine-Tuned)`, `PINN-PlantNet`, `LSTM`, and `HMM` across injectable faults (`IDV(0)` to `IDV(14)`).
- **Interactive Diagnostic Assets:** Native React/SVG **Forecast vs. Fault Detection** scatter plot, **Chronos-3 Context & Text Lab** (`Conditions` / `XMV Impact` toggle), **Per-Fault Detection F1 Heatmap** (clicking any `IDV` header jumps straight to simulating that fault in the PFD), **9x9 Multiclass Confusion Matrix**, and **3-Seed Ablation** table.

### Run the app locally

```bash
# 1. Install Python package + app dependencies
pip install -e ".[app,tsfm,dev]"
pytest

# 2. Start the FastAPI backend (GPU recommended for Chronos-3)
uvicorn backend.app:app --host 127.0.0.1 --port 8000

# 3. In a second terminal, start the React frontend
cd frontend
npm install
npm run dev
```

Open **http://127.0.0.1:5173**.

## Quick start (notebooks only)

Both notebooks auto-download the Braatz TEP `.dat` files if missing and run on a single 8 GB GPU (tested on an NVIDIA RTX 3060 Ti).

```bash
pip install torch numpy pandas scikit-learn matplotlib statsmodels hmmlearn
pip install chronos-forecasting timesfm tsfm-public timestral
```

## License

MIT
