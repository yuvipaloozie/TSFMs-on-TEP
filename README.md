# TSFMs on TEP

I compared 11 models on the Tennessee Eastman Process (TEP) simulator. Zero-shot Chronos-3 had the lowest RMSE during normal operation. When the A feed dropped out, its fault detection F1 was just **0.296**. Adding a small adapter trained on normal operation brought that to **0.999** on the same fault.

## Try it

[Run the interactive app locally](#run-locally) or open a notebook in Colab.

| Experiment | Notebook |
|---|---|
| Forecasting and fault detection | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yuvipaloozie/TSFMs-on-TEP/blob/main/notebooks/01_tep_tsfm_vs_baselines_benchmark.ipynb) |
| Sensor and valve history | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yuvipaloozie/TSFMs-on-TEP/blob/main/notebooks/02_chronos3_text_steering_and_multivariate.ipynb) |
| Operator notes and text steering | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yuvipaloozie/TSFMs-on-TEP/blob/main/notebooks/03_chronos3_text_steering_depth_study.ipynb) |

In the app, pick **IDV(6)** and **A Feed**. Compare zero-shot Chronos-3 with the plant adapter around step 160. Watch what happens to the forecast error once the model has seen a few samples at the new level.

## Forecasting vs. fault detection

A forecast can track a sustained fault so closely that the residual shrinks while the fault is still active. That matters if you use the residual to trigger an alarm.

| Model | Normal RMSE ↓ | Binary F1 ↑ | A-feed loss F1 ↑ |
|---|---:|---:|---:|
| Chronos-3, zero-shot | **0.8672** | 0.685 | 0.296 |
| Chronos-3 + adapter | 0.8961 | 0.824 | 0.999 |
| PINN-PlantNet | 1.0795 | 0.804 | 0.999 |
| Timestral-209M | 1.1180 | 0.541 | 0.226 |
| IBM TTM-R2, fine-tuned | 1.1307 | 0.763 | 0.470 |
| LSTM | 1.2164 | 0.832 | 0.999 |
| TimesFM 2.5 | 1.2184 | 0.653 | 0.289 |
| IBM TTM-R2, zero-shot | 1.2461 | 0.716 | 0.347 |
| ARIMA | 1.2891 | 0.673 | 0.278 |
| TiRex | 1.2940 | 0.628 | 0.281 |
| Gaussian HMM | 1.3016 | **0.845** | 0.999 |

The Gaussian HMM had the highest binary F1 across the eight faults. The last column isolates IDV(6). RMSE uses standardized measurements.

[Forecast scores](results/forecast_leaderboard.csv) · [Detection scores](results/fault_detection_leaderboard.csv) · [Per-fault F1](results/per_fault_f1_matrix.csv) · [Fault diagnosis](results/multiclass_classification_leaderboard.csv)

![Forecast error by model and horizon](results/03_forecast_leaderboard_and_horizon_decay.png)

## Does more context help Chronos-3?

On normal operation, feeding eight measurements into Chronos-3 together lowered MAE by **2.4%** compared with forecasting each one separately. Adding the history of 11 valve signals raised RMSE by **9.6%** versus the eight-signal model.

![Chronos-3 with sensor history, valve positions and text](results/chronos3_text_and_multivariate.png)

## When operator notes help

Suppose the shift log says the A-feed valve will close at handover. What can the model do with that information?

```mermaid
flowchart TD
    Logs["Pre-event operator log"] --> Router["Qwen3-Embedding-0.6B"]
    Router --> Gate{"Steer the forecast?"}
    Gate -->|Yes| Prompt["Chronos-3 v1 statement<br/>Optional value hints"]
    Gate -->|No| Silent["Silence gate<br/>text = None"]
    Sensor["Sensor history<br/>Physical units"] --> Model["Chronos-3"]
    Prompt --> Model
    Silent --> Model
    Model --> Forecast["Forecast quantiles<br/>P10 · P50 · P90"]

    classDef active fill:#e5f5ef,stroke:#146958,color:#114c42
    classDef core fill:#163548,stroke:#163548,color:#ffffff
    classDef bypass fill:#f4f5f6,stroke:#788591,color:#384858,stroke-dasharray: 5 4
    class Prompt,Forecast active
    class Model core
    class Silent bypass
```

I tested three versions of the same A-feed isolation scenario. The forecast starts at the event, before the model sees any post-event samples.

| Input | A-feed RMSE (kscmh) |
|---|---:|
| Sensor history alone | 0.2565 |
| Structured note describing a sustained drop | 0.0915 |
| Same note with the target flow set to zero | 0.0012 |

In the last run, the note gives away the final flow. That makes it a test of a **planned isolation**. Predicting an unexpected trip is a separate problem.

A false feed-drop note during normal operation raised RMSE from 0.0443 to 0.2232 kscmh. The router got [17 of 18 example logs](results/chronos3_semantic_router_eval.csv) right. Its one mistake? It read a routine handover as a feed isolation.

![Forecasts with and without structured event notes](results/chronos3_v1_forecast_traces.png)

[All nine cases](results/chronos3_v1_8regime_study.csv) · [Rolling windows](results/chronos3_robustness_and_false_alarm.csv) · [False alarms](results/chronos3_false_alarm_stress.csv)

## Run locally

Use Python 3.11+ and Node.js. From the repo root, start the FastAPI server in a virtual environment.

```bash
python -m pip install -e ".[app,tsfm,dev]"
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the React app.

```bash
cd frontend
npm install
npm run dev
```

Open **http://127.0.0.1:5173**. The first run downloads the [Braatz TEP data](https://github.com/camaramm/tennessee-eastman-profBraatz) and trains the local models. Chronos-3 and TTM load on demand. A GPU helps.

Each sample on the flowsheet represents three minutes of simulated operation. Each forecast uses 128 samples of history and looks 32 steps ahead (96 minutes). The alarm score uses the next four samples, so it would take 12 minutes to confirm in real time.

[Signal and fault configuration](configs/braatz_tep.yaml) · [Backend](backend/app.py) · [Frontend](frontend/src) · [Tests](tests)

## License

MIT
