"""FastAPI backend for TEP Forecast Bench (TSFMs on TEP): live telemetry, fault injection, and real-time TSFM + PINN inference."""
import asyncio, json, os, re, threading, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch.nn.functional as F
from hmmlearn.hmm import GaussianHMM
from sklearn.linear_model import Ridge

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from industrial_fm.data import build_tep_splits, load_tep_dat
from industrial_fm.models import (
    MultivariateLSTM,
    PINNPlantNet,
    predict_torch_windows,
    train_torch_forecaster,
)
from industrial_fm.physics import (
    TEP_PLANT_EDGES,
    build_plant_adjacency,
    build_sensor_metadata_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(title="TEP Forecast Bench — TSFMs on TEP", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATE: dict = {}
CHRONOS_LOCK = threading.Lock()

AVAILABLE_MODELS = [
    "Chronos-3 (Zero-Shot)",
    "Chronos-3 + Plant Adapter",
    "IBM TTM-R2 (Fine-Tuned)",
    "PINN-PlantNet",
    "LSTM (Tuned)",
    "HMM (Tuned)",
]


def _smooth_l2(z_err: np.ndarray) -> np.ndarray:
    raw = np.sqrt(np.mean(z_err ** 2, axis=1))
    return pd.Series(raw).rolling(3, min_periods=1).mean().values


def _pad_left(X_win: np.ndarray, target_len: int) -> np.ndarray:
    if X_win.shape[1] >= target_len:
        return X_win[:, -target_len:, :]
    pad = np.repeat(X_win[:, :1, :], target_len - X_win.shape[1], axis=1)
    return np.concatenate([pad, X_win], axis=1)


def _init_engine():
    if STATE.get("ready"):
        return
    cfg = yaml.safe_load((ROOT / "configs" / "braatz_tep.yaml").read_text(encoding="utf-8"))
    splits = build_tep_splits(cfg, ROOT)
    n_sig = len(splits.signal_cols)
    horizon = int(cfg["dataset"]["horizon"])
    ctx = int(cfg["dataset"]["context_len"])

    A_real = build_plant_adjacency(n_sig, mode="real")
    meta_real = build_sensor_metadata_matrix(cfg["signals"], shuffle=False)

    # Fast local models initialized immediately (~5s on GPU)
    pinn = PINNPlantNet(n_sig, horizon, A_real, use_graph=True, meta_mat=meta_real)
    pinn, _ = train_torch_forecaster(
        pinn, splits.X_dl_tr, splits.Y_dl_tr, splits.X_dl_va, splits.Y_dl_va,
        device=DEVICE, epochs=45, patience=10, batch_size=32, lr=1e-3, use_physics_loss=True, seed=42,
    )

    lstm = MultivariateLSTM(n_sig, horizon, hidden_size=128, num_layers=2, dropout=0.2)
    lstm, _ = train_torch_forecaster(
        lstm, splits.X_dl_tr, splits.Y_dl_tr, splits.X_dl_va, splits.Y_dl_va,
        device=DEVICE, epochs=45, patience=10, batch_size=32, lr=3e-4, use_physics_loss=False, seed=42,
    )

    hmm = GaussianHMM(n_components=7, covariance_type="diag", n_iter=150, random_state=42).fit(splits.X_train_sc)
    A_pows = [np.linalg.matrix_power(hmm.transmat_, h) for h in range(1, horizon + 1)]
    hmm_cov = hmm.covars_
    hmm_stds = np.sqrt(np.diagonal(hmm_cov, axis1=1, axis2=2) if hmm_cov.ndim == 3 else hmm_cov)

    def predict_hmm_single(x_ctx: np.ndarray):
        post = hmm.predict_proba(x_ctx)[-1]
        pt = np.zeros((horizon, n_sig), dtype=np.float32)
        sd = np.zeros((horizon, n_sig), dtype=np.float32)
        for h in range(horizon):
            pi_h = post @ A_pows[h]
            mu_h = pi_h @ hmm.means_
            var_h = pi_h @ (hmm_stds ** 2 + hmm.means_ ** 2) - mu_h ** 2
            pt[h] = mu_h
            sd[h] = np.sqrt(np.maximum(var_h, 1e-6))
        return pt, pt - 1.2816 * sd, pt + 1.2816 * sd

    def predict_torch_single(net, x_ctx: np.ndarray, mc: int = 12):
        bx = torch.tensor(x_ctx[None, :, :], dtype=torch.float32, device=DEVICE)
        net.eval()
        with torch.no_grad():
            pt = net(bx)[0].cpu().numpy().astype(np.float32)
        net.train()
        with torch.no_grad():
            samps = np.stack([net(bx)[0].cpu().numpy() for _ in range(mc)], axis=0)
        net.eval()
        return pt, np.percentile(samps, 10, axis=0).astype(np.float32), np.percentile(samps, 90, axis=0).astype(np.float32)

    models_meta = {}
    for m_name, fn in [
        ("PINN-PlantNet", lambda X: predict_torch_windows(pinn, X, DEVICE)[0]),
        ("LSTM (Tuned)", lambda X: predict_torch_windows(lstm, X, DEVICE)[0]),
        ("HMM (Tuned)", lambda X: np.stack([predict_hmm_single(x)[0] for x in X], axis=0)),
    ]:
        val_pred = fn(splits.X_fc_val)
        val_err = (splits.Y_fc_val - val_pred).reshape(-1, n_sig)
        mu, sd = val_err.mean(axis=0), val_err.std(axis=0) + 1e-6
        tau = float(np.percentile(_smooth_l2((val_err - mu) / sd), 99.0))
        models_meta[m_name] = {"mu": mu, "sd": sd, "tau": tau}

    fault_series_sc, fault_series_phys = {}, {}
    for fid_raw, meta in cfg["faults"].items():
        fid = int(fid_raw)
        df_f = load_tep_dat(ROOT / cfg["dataset"]["raw_dir"], f"{meta['prefix']}_te.dat")[splits.signal_cols]
        fault_series_phys[fid] = df_f.values.astype(np.float32)
        fault_series_sc[fid] = splits.scaler.transform(df_f.values).astype(np.float32)

    ablation_path = ROOT / "results" / "phase1_ablation_summary.json"
    if not ablation_path.exists():
        ablation_path = ROOT / "outputs" / "phase1_ablation_summary.json"
    ablation_summary = json.loads(ablation_path.read_text(encoding="utf-8")) if ablation_path.exists() else {}

    STATE.update({
        "ready": True,
        "cfg": cfg,
        "splits": splits,
        "pinn": pinn,
        "lstm": lstm,
        "hmm_fn": predict_hmm_single,
        "torch_fn": predict_torch_single,
        "models_meta": models_meta,
        "fault_series_sc": fault_series_sc,
        "fault_series_phys": fault_series_phys,
        "ablation_summary": ablation_summary,
        "ctx": ctx,
        "horizon": horizon,
        "chronos_pipe": None,
        "chronos_adapter": None,
        "ttm_model": None,
        "anomaly_traces": {},  # (fault_id, model_name) -> list[{step, score}]
    })


def _ensure_chronos():
    """Lazy-loads Chronos-3 (small) + fits Ridge Plant Adapter strictly on TRAIN_NORM once."""
    if STATE["chronos_pipe"] is not None:
        return
    from chronos import Chronos3Pipeline
    splits = STATE["splits"]
    horizon = STATE["horizon"]
    n_sig = len(splits.signal_cols)

    pipe = Chronos3Pipeline.from_pretrained("amazon/chronos-3-small", device_map=DEVICE)

    def predict_batch(X_win: np.ndarray):
        N, _, C = X_win.shape
        series = [torch.tensor(X_win[i, :, c], dtype=torch.float32) for i in range(N) for c in range(C)]
        q_out, _ = pipe.predict_quantiles(series, prediction_length=horizon, quantile_levels=[0.1, 0.5, 0.9])
        q_arr = np.stack([t.detach().cpu().numpy().squeeze() for t in q_out], axis=0) if isinstance(q_out, list) else q_out.detach().cpu().numpy()
        if q_arr.ndim == 4:
            q_arr = q_arr.squeeze(1)
        reshape = lambda x: x.reshape(N, C, horizon).transpose(0, 2, 1).astype(np.float32)
        return reshape(q_arr[:, :, 1]), reshape(q_arr[:, :, 0]), reshape(q_arr[:, :, 2])

    # Fit Ridge adapter strictly on TRAIN_NORM
    tr_pred, _, _ = predict_batch(splits.X_fc_tr)
    def feat_fn(p_win, X_win):
        last = np.repeat(X_win[:, -1:, :], p_win.shape[1], axis=1)
        return np.concatenate([p_win, last], axis=-1).reshape(-1, 2 * n_sig)

    adapter = Ridge(alpha=50.0).fit(feat_fn(tr_pred, splits.X_fc_tr), splits.Y_fc_tr.reshape(-1, n_sig))

    # Calibrate thresholds strictly on unseen VAL_NORM
    va_pred, _, _ = predict_batch(splits.X_fc_val)
    va_ad = adapter.predict(feat_fn(va_pred, splits.X_fc_val)).reshape(va_pred.shape).astype(np.float32)

    for m_name, vp in [("Chronos-3 (Zero-Shot)", va_pred), ("Chronos-3 + Plant Adapter", va_ad)]:
        ve = (splits.Y_fc_val - vp).reshape(-1, n_sig)
        mu, sd = ve.mean(axis=0), ve.std(axis=0) + 1e-6
        tau = float(np.percentile(_smooth_l2((ve - mu) / sd), 99.0))
        STATE["models_meta"][m_name] = {"mu": mu, "sd": sd, "tau": tau}

    STATE["chronos_pipe"] = pipe
    STATE["chronos_batch_fn"] = predict_batch
    STATE["chronos_adapter"] = adapter
    STATE["chronos_feat_fn"] = feat_fn


def _ensure_ttm():
    """Lazy-loads IBM Granite TTM-R2 and fine-tunes channel-mixing head on TRAIN_NORM (~5s on GPU)."""
    if STATE["ttm_model"] is not None:
        return
    from tsfm_public import TinyTimeMixerForPrediction
    from torch.utils.data import DataLoader, TensorDataset

    splits = STATE["splits"]
    horizon = STATE["horizon"]
    n_sig = len(splits.signal_cols)
    ttm = TinyTimeMixerForPrediction.from_pretrained(
        "ibm-granite/granite-timeseries-ttm-r2", revision="main",
        num_input_channels=n_sig, prediction_channel_indices=list(range(n_sig)),
        decoder_mode="mix_channel", fcm_context_length=1, fcm_use_mixer=True,
        fcm_mix_layers=2, enable_forecast_channel_mixing=True, head_dropout=0.2,
    ).to(DEVICE)
    for p in ttm.backbone.parameters():
        p.requires_grad = False

    ctx_len = ttm.config.context_length
    tr_dl = DataLoader(TensorDataset(torch.tensor(_pad_left(splits.X_dl_tr, ctx_len)), torch.tensor(splits.Y_dl_tr)), batch_size=32, shuffle=True)
    opt = torch.optim.AdamW([p for p in ttm.parameters() if p.requires_grad], lr=2e-3, weight_decay=1e-3)
    crit = torch.nn.MSELoss()
    for _ in range(20):
        ttm.train()
        for bx, by in tr_dl:
            opt.zero_grad()
            loss = crit(ttm(past_values=bx.to(DEVICE)).prediction_outputs[:, :horizon, :], by.to(DEVICE))
            loss.backward()
            opt.step()
    ttm.eval()

    with torch.no_grad():
        va_x = torch.tensor(_pad_left(splits.X_fc_val, ctx_len), dtype=torch.float32, device=DEVICE)
        va_pred = ttm(past_values=va_x).prediction_outputs[:, :horizon, :].cpu().numpy()
    ve = (splits.Y_fc_val - va_pred).reshape(-1, n_sig)
    mu, sd = ve.mean(axis=0), ve.std(axis=0) + 1e-6
    tau = float(np.percentile(_smooth_l2((ve - mu) / sd), 99.0))
    STATE["models_meta"]["IBM TTM-R2 (Fine-Tuned)"] = {"mu": mu, "sd": sd, "tau": tau}
    STATE["ttm_model"] = ttm
    STATE["ttm_ctx"] = ctx_len


def compute_snapshot(fault_id: int, model_name: str, step: int) -> dict:
    _init_engine()
    splits = STATE["splits"]
    ctx = STATE["ctx"]
    horizon = STATE["horizon"]
    series_sc = STATE["fault_series_sc"][fault_id]
    series_phys = STATE["fault_series_phys"][fault_id]
    max_step = len(series_sc) - horizon - 1
    t = max(ctx, min(int(step), max_step))

    x_ctx = series_sc[t - ctx : t]
    y_true_sc = series_sc[t : t + horizon]
    y_true_phys = series_phys[t : t + horizon]
    hist_phys = series_phys[t - 48 : t]

    t0 = time.perf_counter()
    if model_name in ("Chronos-3 (Zero-Shot)", "Chronos-3 + Plant Adapter"):
        _ensure_chronos()
        pt_b, q10_b, q90_b = STATE["chronos_batch_fn"](x_ctx[None, :, :])
        if model_name == "Chronos-3 + Plant Adapter":
            f_in = STATE["chronos_feat_fn"](pt_b, x_ctx[None, :, :])
            pt_ad = STATE["chronos_adapter"].predict(f_in).reshape(pt_b.shape).astype(np.float32)
            shift = pt_ad - pt_b
            pt_sc, q10_sc, q90_sc = pt_ad[0], (q10_b + shift)[0], (q90_b + shift)[0]
        else:
            pt_sc, q10_sc, q90_sc = pt_b[0], q10_b[0], q90_b[0]
    elif model_name == "IBM TTM-R2 (Fine-Tuned)":
        _ensure_ttm()
        xp = _pad_left(x_ctx[None, :, :], STATE["ttm_ctx"])
        with torch.no_grad():
            pt_sc = STATE["ttm_model"](past_values=torch.tensor(xp, dtype=torch.float32, device=DEVICE)).prediction_outputs[0, :horizon, :].cpu().numpy().astype(np.float32)
        sd_ref = STATE["models_meta"][model_name]["sd"]
        q10_sc, q90_sc = pt_sc - 1.28 * sd_ref, pt_sc + 1.28 * sd_ref
    elif model_name == "PINN-PlantNet":
        pt_sc, q10_sc, q90_sc = STATE["torch_fn"](STATE["pinn"], x_ctx)
    elif model_name == "LSTM (Tuned)":
        pt_sc, q10_sc, q90_sc = STATE["torch_fn"](STATE["lstm"], x_ctx)
    else:
        model_name = "HMM (Tuned)"
        pt_sc, q10_sc, q90_sc = STATE["hmm_fn"](x_ctx)
    lat_ms = (time.perf_counter() - t0) * 1000.0

    pt_phys = splits.scaler.inverse_transform(pt_sc)
    q10_phys = splits.scaler.inverse_transform(q10_sc)
    q90_phys = splits.scaler.inverse_transform(q90_sc)

    mm = STATE["models_meta"][model_name]
    err_block = y_true_sc[:4] - pt_sc[:4]
    z_err = (err_block - mm["mu"]) / mm["sd"]
    per_sensor_z = np.mean(np.abs(z_err), axis=0)
    anomaly_score = float(np.sqrt(np.mean(z_err ** 2)))
    tau = mm["tau"]
    is_alarm = anomaly_score > tau

    # Track rolling anomaly trendline per (fault_id, model_name)
    trace_key = (fault_id, model_name)
    trace = STATE["anomaly_traces"].setdefault(trace_key, [])
    if not trace or trace[-1]["step"] != t:
        if trace and t < trace[-1]["step"]:
            trace.clear()
        trace.append({"step": t, "score": round(anomaly_score, 3), "tau": round(tau, 3)})
        if len(trace) > 50:
            del trace[:-50]

    dp_actual = float(y_true_phys[0, 1] - y_true_phys[0, 4])
    dp_pred = float(np.mean(pt_phys[:, 1] - pt_phys[:, 4]))
    dp_err_kpa = float(abs(dp_pred - splits.nominal_dp_7_13))

    unit_map = {"feed": [0], "reactor": [1, 2], "separator": [3, 4], "stripper": [5, 6], "compressor": [7]}
    units = {}
    for uname, idxs in unit_map.items():
        u_score = float(np.max(per_sensor_z[idxs]))
        status = "fault" if (is_alarm and u_score > tau * 0.85) else ("warning" if u_score > tau * 0.55 else "normal")
        units[uname] = {
            "status": status,
            "max_z": round(u_score, 3),
            "sensors": {
                splits.signal_cols[i]: {
                    "value": round(float(series_phys[t - 1, i]), 3),
                    "z_value": round(float(series_sc[t - 1, i]), 3),
                    "pred_next": round(float(pt_phys[0, i]), 3),
                    "z_residual": round(float(per_sensor_z[i]), 3),
                }
                for i in idxs
            },
        }

    trajectories = {
        col: {
            "history": [round(float(v), 4) for v in hist_phys[:, i]],
            "actual": [round(float(v), 4) for v in y_true_phys[:, i]],
            "pred": [round(float(v), 4) for v in pt_phys[:, i]],
            "q10": [round(float(v), 4) for v in q10_phys[:, i]],
            "q90": [round(float(v), 4) for v in q90_phys[:, i]],
        }
        for i, col in enumerate(splits.signal_cols)
    }

    return {
        "step": t,
        "fault_id": fault_id,
        "fault_active_ground_truth": bool(fault_id != 0 and t >= 160),
        "model": model_name,
        "latency_ms": round(lat_ms, 2),
        "anomaly_score": round(anomaly_score, 3),
        "threshold_tau": round(tau, 3),
        "alarm_active": is_alarm,
        "dp_actual_kpa": round(dp_actual, 2),
        "dp_pred_kpa": round(dp_pred, 2),
        "dp_nominal_kpa": round(splits.nominal_dp_7_13, 2),
        "dp_err_kpa": round(dp_err_kpa, 3),
        "units": units,
        "trajectories": trajectories,
        "anomaly_trace": list(trace),
    }


@app.on_event("startup")
def on_startup():
    _init_engine()


@app.get("/api/meta")
def get_meta():
    _init_engine()
    cfg = STATE["cfg"]
    return {
        "device": DEVICE,
        "signals": cfg["signals"],
        "faults": {int(k): v for k, v in cfg["faults"].items()},
        "models": AVAILABLE_MODELS,
        "edges": TEP_PLANT_EDGES,
        "ablation_summary": STATE["ablation_summary"],
        "step_min": STATE["ctx"],
        "step_max": 920,
        "fault_onset": 160,
    }


@app.get("/api/snapshot")
def get_snapshot(fault_id: int = Query(6), model: str = Query("Chronos-3 (Zero-Shot)"), step: int = Query(180)):
    return compute_snapshot(fault_id=fault_id, model_name=model, step=step)


def _model_family(name: str) -> str:
    n = name.lower()
    if "adapter" in n or "fine-tuned" in n:
        return "Adapted TSFM"
    if any(k in n for k in ("chronos", "timesfm", "ttm", "tirex", "timestral")):
        return "Zero-Shot TSFM"
    return "Physics / Classical"


def _compute_multiclass_cm() -> dict:
    """Compute a real multiclass fault confusion matrix on Braatz TEP test files (Normal + 8 faults)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import confusion_matrix, accuracy_score, f1_score

    _init_engine()
    splits = STATE["splits"]
    cfg = STATE["cfg"]
    fault_ids = [0, 1, 4, 5, 6, 8, 11, 13, 14]
    labels = ["Normal"] + [f"IDV({f})" for f in fault_ids if f != 0]

    # Build train features from dXX.dat (normal + 8 training fault runs) and test from dXX_te.dat (t >= 160)
    X_tr_list, y_tr_list, X_te_list, y_te_list = [], [], [], []
    data_dir = ROOT / "data" / "tep_raw"
    sig_cols = splits.signal_cols

    def featurize(arr_sc: np.ndarray) -> np.ndarray:
        # Rolling 8-step mean, std, and last value across all 8 process sensors (24 features)
        df = pd.DataFrame(arr_sc)
        m = df.rolling(8, min_periods=1).mean().values
        s = df.rolling(8, min_periods=1).std().fillna(0.0).values
        return np.concatenate([arr_sc, m, s], axis=1)

    for cls_idx, fid in enumerate(fault_ids):
        tr_name = "d00.dat" if fid == 0 else f"d{fid:02d}.dat"
        te_name = "d00_te.dat" if fid == 0 else f"d{fid:02d}_te.dat"
        if not (data_dir / tr_name).exists() or not (data_dir / te_name).exists():
            continue
        tr_df = load_tep_dat(data_dir, tr_name)
        te_df = load_tep_dat(data_dir, te_name)
        tr_sc = splits.scaler.transform(tr_df[sig_cols].values)
        te_sc = splits.scaler.transform(te_df[sig_cols].values)
        # Slice test post-fault onset (t >= 160, stride 2 for clean balanced evaluation)
        te_slice = te_sc[160:860:2] if fid != 0 else te_sc[160:860:2]
        X_tr_list.append(featurize(tr_sc))
        y_tr_list.append(np.full(len(tr_sc), cls_idx, dtype=int))
        X_te_list.append(featurize(te_slice))
        y_te_list.append(np.full(len(te_slice), cls_idx, dtype=int))

    X_tr = np.vstack(X_tr_list)
    y_tr = np.concatenate(y_tr_list)
    X_te = np.vstack(X_te_list)
    y_te = np.concatenate(y_te_list)

    clf = RandomForestClassifier(n_estimators=120, max_depth=14, random_state=42, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    cm = confusion_matrix(y_te, y_pred, labels=list(range(len(labels))))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)

    return {
        "labels": labels,
        "counts": cm.tolist(),
        "normalized": np.round(cm_norm, 4).tolist(),
        "accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_te, y_pred, average="macro")), 4),
        "classifier": "Sensor-Residual Random Forest (8 XMEAS rolling stats)",
    }


@app.get("/api/benchmark")
def get_benchmark():
    if "benchmark_cache" in STATE:
        return STATE["benchmark_cache"]

    bench_dir = ROOT / "results"
    tsfm_res_dir = ROOT / "results"

    fc_df = pd.read_csv(bench_dir / "forecast_leaderboard.csv") if (bench_dir / "forecast_leaderboard.csv").exists() else pd.DataFrame()
    fd_df = pd.read_csv(bench_dir / "fault_detection_leaderboard.csv") if (bench_dir / "fault_detection_leaderboard.csv").exists() else pd.DataFrame()
    mc_df = pd.read_csv(bench_dir / "multiclass_classification_leaderboard.csv") if (bench_dir / "multiclass_classification_leaderboard.csv").exists() else pd.DataFrame()
    pf_df = pd.read_csv(bench_dir / "per_fault_f1_matrix.csv", index_col=0) if (bench_dir / "per_fault_f1_matrix.csv").exists() else pd.DataFrame()
    c3_df = pd.read_csv(tsfm_res_dir / "chronos3_text_multivariate_summary.csv") if (tsfm_res_dir / "chronos3_text_multivariate_summary.csv").exists() else pd.DataFrame()
    c3_flt_df = pd.read_csv(tsfm_res_dir / "chronos3_fault_steering_summary.csv") if (tsfm_res_dir / "chronos3_fault_steering_summary.csv").exists() else pd.DataFrame()

    # Merge 11-model combined leaderboard
    fc_map = {row["Model"]: row.to_dict() for _, row in fc_df.iterrows()} if not fc_df.empty else {}
    fd_map = {row["Model"]: row.to_dict() for _, row in fd_df.iterrows()} if not fd_df.empty else {}
    mc_map = {row["Model"]: row.to_dict() for _, row in mc_df.iterrows()} if not mc_df.empty else {}

    all_models = list(dict.fromkeys(list(fc_map.keys()) + list(fd_map.keys())))
    models_combined = []
    for m in all_models:
        fc = fc_map.get(m, {})
        fd = fd_map.get(m, {})
        mc = mc_map.get(m, {})
        pf = pf_df.loc[m].to_dict() if (not pf_df.empty and m in pf_df.index) else {}
        models_combined.append({
            "model": m,
            "family": _model_family(m),
            "rmse": None if pd.isna(fc.get("RMSE")) else round(float(fc["RMSE"]), 4),
            "mae": None if pd.isna(fc.get("MAE")) else round(float(fc["MAE"]), 4),
            "r2": None if pd.isna(fc.get("R2")) else round(float(fc["R2"]), 4),
            "picp_80": None if pd.isna(fc.get("PICP_80%")) else round(float(fc["PICP_80%"]), 2),
            "dp_err_kpa": None if pd.isna(fc.get("Phys_dP_Err_kPa")) else round(float(fc["Phys_dP_Err_kPa"]), 3),
            "latency_ms": None if pd.isna(fc.get("Latency_ms_per_win")) else round(float(fc["Latency_ms_per_win"]), 2),
            "fault_f1": None if pd.isna(fd.get("F1_Score")) else round(float(fd["F1_Score"]), 4),
            "roc_auc": None if pd.isna(fd.get("ROC_AUC")) else round(float(fd["ROC_AUC"]), 4),
            "far_pct": None if pd.isna(fd.get("FAR_%")) else round(float(fd["FAR_%"]), 2),
            "delay_steps": None if pd.isna(fd.get("Mean_Delay_Steps")) else round(float(fd["Mean_Delay_Steps"]), 2),
            "multiclass_f1": None if pd.isna(mc.get("Macro_F1")) else round(float(mc["Macro_F1"]), 4),
            "multiclass_acc": None if pd.isna(mc.get("MultiClass_Accuracy")) else round(float(mc["MultiClass_Accuracy"]), 4),
            "idv6_f1": round(float(pf["IDV(6)"]), 4) if "IDV(6)" in pf else None,
        })

    heatmap = {
        "faults": list(pf_df.columns) if not pf_df.empty else [],
        "rows": [
            {
                "model": str(idx),
                "family": _model_family(str(idx)),
                "scores": {col: round(float(pf_df.loc[idx, col]), 4) for col in pf_df.columns},
                "mean_f1": round(float(pf_df.loc[idx].mean()), 4),
            }
            for idx in pf_df.index
        ] if not pf_df.empty else [],
    }

    payload = {
        "models": models_combined,
        "per_fault_heatmap": heatmap,
        "confusion_matrix": _compute_multiclass_cm(),
        "chronos3_ablation": c3_df.to_dict(orient="records") if not c3_df.empty else [],
        "chronos3_fault_steering": c3_flt_df.to_dict(orient="records") if not c3_flt_df.empty else [],
    }
    STATE["benchmark_cache"] = payload
    return payload


# ==============================================================================
# Chronos-3 Official v1 Prompt-Steering & Zero-Extra-VRAM Semantic Router API
# ==============================================================================

ROUTER_PROTOTYPES = {
    "LEVEL_SHIFT_DOWN": "Step drop, valve closure, feed isolation, or sudden lasting decrease to a lower baseline or zero.",
    "LEVEL_SHIFT_UP": "Step increase, feed ratio switch upward, or sudden lasting rise to a higher baseline.",
    "IMPULSE_UP": "Brief positive spike, temporary upward thermal shock or cooling switchover that recovers quickly.",
    "IMPULSE_DOWN": "Brief negative dip, temporary downward drop or transient excursion that recovers quickly.",
    "DRIFT_DOWN": "Slow gradual downward drift, steady decline, fouling, or falling trend over the horizon.",
    "DRIFT_UP": "Slow gradual upward drift, steady ramp, buildup, or rising trend over the horizon.",
    "VOLATILITY_UP": "Control valve sticking, hunting, unstable utility noise, erratic swings, or much higher volatility.",
    "ROUTINE_SILENCE": "Routine shift handover, normal steady state operation, all units green, no planned changes or interventions.",
}

STEERING_PRESETS = [
    {
        "id": "idv6_isolation",
        "label": "IDV(6) Feed Isolation",
        "fault_id": 6,
        "sensor": "XMEAS_1",
        "sensor_name": "A_Feed",
        "unit": "kscmh",
        "cutoff": 160,
        "raw_log": "isolating A-fd blk vlv @ shift chg; flow going to 0",
        "expected_gate": "FEED_ISOLATION",
    },
    {
        "id": "idv1_ratio",
        "label": "IDV(1) Feed-Ratio Step",
        "fault_id": 1,
        "sensor": "XMEAS_1",
        "sensor_name": "A_Feed",
        "unit": "kscmh",
        "cutoff": 160,
        "raw_log": "planned A/C feed ratio switch at 08:00; raising A-feed makeup flow to a higher baseline",
        "expected_gate": "FEED_STEP_UP",
    },
    {
        "id": "idv4_cooling",
        "label": "IDV(4) Cooling Switch",
        "fault_id": 4,
        "sensor": "XMEAS_9",
        "sensor_name": "Reactor_Temp",
        "unit": "C",
        "cutoff": 160,
        "raw_log": "CW hdr swap in progress, expect brief rx T bump before PID catches",
        "expected_gate": "COOLING_IMPULSE",
    },
    {
        "id": "idv14_stiction",
        "label": "IDV(14) Sticky Valve",
        "fault_id": 14,
        "sensor": "XMEAS_9",
        "sensor_name": "Reactor_Temp",
        "unit": "C",
        "cutoff": 160,
        "raw_log": "rx CW control valve sticking and hunting, expect wide temp swings",
        "expected_gate": "VOLATILITY_WARNING",
    },
    {
        "id": "idv11_noise",
        "label": "IDV(11) CW Noise",
        "fault_id": 11,
        "sensor": "XMEAS_9",
        "sensor_name": "Reactor_Temp",
        "unit": "C",
        "cutoff": 160,
        "raw_log": "unstable cooling water supply causing erratic high-variance reactor temperature fluctuations",
        "expected_gate": "VOLATILITY_WARNING",
    },
    {
        "id": "normal_handover",
        "label": "Normal Handover (Silence)",
        "fault_id": 0,
        "sensor": "XMEAS_7",
        "sensor_name": "Reactor_Press",
        "unit": "kPa",
        "cutoff": 240,
        "raw_log": "all units green, routine shift handover, no work planned",
        "expected_gate": "ROUTINE_SILENCE",
    },
    {
        "id": "false_alarm_stress",
        "label": "False-Alarm Stress Test",
        "fault_id": 0,
        "sensor": "XMEAS_1",
        "sensor_name": "A_Feed",
        "unit": "kscmh",
        "cutoff": 240,
        "raw_log": "isolating A-fd blk vlv @ shift chg; flow going to 0",
        "expected_gate": "FEED_ISOLATION",
    },
]


class SteeringRequest(BaseModel):
    fault_id: int = 6
    sensor: str = "XMEAS_1"
    cutoff: int = 160
    raw_log: str = "isolating A-fd blk vlv @ shift chg; flow going to 0"
    use_value_hints: bool = True
    silence_gate_enabled: bool = True
    confidence_margin: float = 0.015
    compare_raw_prose: bool = False


def _embed_qwen3(texts: list[str]) -> np.ndarray:
    _ensure_chronos()
    pipe = STATE["chronos_pipe"]
    with CHRONOS_LOCK:
        tok, mdl = pipe.text_encoder._load()
        torch.set_default_dtype(torch.float32)
        param = next(mdl.parameters())
        dev = param.device
        mdl_dtype = param.dtype
        enc = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
        with torch.no_grad():
            if dev.type == "cuda" and mdl_dtype in (torch.bfloat16, torch.float16):
                with torch.amp.autocast("cuda", dtype=mdl_dtype):
                    out = mdl(**enc)
            else:
                out = mdl(**enc)
            seq_lens = enc["attention_mask"].sum(dim=1) - 1
            b_idx = torch.arange(out.last_hidden_state.size(0), device=dev)
            pooled = out.last_hidden_state[b_idx, seq_lens]
            pooled = F.normalize(pooled.float(), p=2, dim=-1)
    return pooled.cpu().numpy()


def _route_operator_log(raw_log: str, confidence_margin: float = 0.015, silence_gate_enabled: bool = True):
    intent_names = list(ROUTER_PROTOTYPES.keys())
    if "router_proto_embs" not in STATE or STATE.get("router_proto_keys") != intent_names:
        STATE["router_proto_embs"] = _embed_qwen3([ROUTER_PROTOTYPES[k] for k in intent_names])
        STATE["router_proto_keys"] = intent_names
    proto_embs = STATE["router_proto_embs"]
    log_emb = _embed_qwen3([raw_log.strip() or "routine steady state"])[0]
    sims = (proto_embs @ log_emb).tolist()
    scores = {name: round(float(s), 4) for name, s in zip(intent_names, sims)}
    order = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)
    best_intent = intent_names[order[0]]
    margin = float(sims[order[0]] - sims[order[1]])

    gated_to_silence = False
    gate_reason = "Active event matched"
    if not raw_log.strip():
        best_intent = "ROUTINE_SILENCE"
        gated_to_silence = True
        gate_reason = "Empty log -> Silence Gate"
    elif silence_gate_enabled and best_intent == "ROUTINE_SILENCE":
        gated_to_silence = True
        gate_reason = "Routine handover -> Silence Gate (text = None)"
    elif silence_gate_enabled and margin < confidence_margin:
        gated_to_silence = True
        gate_reason = f"Low margin ({margin:.3f}) -> Safe Silence Gate"

    return {
        "scores": scores,
        "top_matches": [
            {"intent": intent_names[idx], "score": round(float(sims[idx]), 3)}
            for idx in order[:3]
        ],
        "embedding_dim": int(len(log_emb)),
        "embedding_preview": [round(float(v), 4) for v in log_emb[:6]],
        "top_intent": best_intent,
        "top_cosine": round(float(sims[order[0]]), 4),
        "margin": round(margin, 4),
        "gated_to_silence": gated_to_silence,
        "gate_reason": gate_reason,
    }


def _extract_nl_slots(raw_log: str, horizon: int) -> dict:
    """Extracts optional timing, duration, percentage, target value, and volatility multiplier from free text."""
    txt = raw_log.lower()
    slots: dict = {}

    # Start step: "at step 8", "in 6 steps", "after 15 min"
    m_start = re.search(r"(?:at|in|after|starting(?:\s+at)?)\s+step\s*(\d+)", txt)
    if not m_start:
        m_start = re.search(r"(?:in|after)\s+(\d+)\s*steps?", txt)
    if m_start:
        slots["start_step"] = max(0, min(horizon - 2, int(m_start.group(1))))
    else:
        m_min = re.search(r"(?:in|after)\s+(\d+)\s*(?:min|mins|minutes)", txt)
        if m_min:
            slots["start_step"] = max(0, min(horizon - 2, int(round(int(m_min.group(1)) / 3.0))))

    # Duration: "over 10 steps", "for 6 steps", "over 24 minutes"
    m_dur = re.search(r"(?:over|for|lasting)\s+(\d+)\s*steps?", txt)
    if m_dur:
        slots["duration"] = max(2, min(horizon, int(m_dur.group(1))))
    else:
        m_dmin = re.search(r"(?:over|for|lasting)\s+(\d+)\s*(?:min|mins|minutes)", txt)
        if m_dmin:
            slots["duration"] = max(2, min(horizon, int(round(int(m_dmin.group(1)) / 3.0))))

    # Percentage: "by 40%", "50% drop", "cut in half"
    m_pct = re.search(r"(\d+(?:\.\d+)?)\s*%", txt)
    if m_pct:
        slots["pct"] = float(m_pct.group(1))
    elif "half" in txt:
        slots["pct"] = 50.0
    elif "double" in txt or "2x" in txt:
        slots["pct"] = 100.0

    # Volatility multiplier: "4x", "3.5 times"
    m_mult = re.search(r"(\d+(?:\.\d+)?)\s*(?:x\b|times)", txt)
    if m_mult:
        slots["mult"] = max(0.5, min(12.0, float(m_mult.group(1))))

    # Explicit target number: "to 0", "-> 0", "at 2750", "reach 121.0"
    m_tgt = re.search(r"(?:to|->|at|reach|around|roughly|near|below|above)\s+(-?\d+(?:\.\d+)?)(?!\s*(?:%|x\b|step|min|hr|hour))", txt)
    if m_tgt:
        slots["target_val"] = float(m_tgt.group(1))
    elif re.search(r"\b(?:zero|shut(?:down)?|cutout|isolat)\b", txt):
        slots["zero_hint"] = True

    return slots


def _build_v1_statement(intent: str, raw_log: str, ctx: np.ndarray, nom_mean: float, horizon: int, use_value_hints: bool):
    from chronos.chronos3.text.translation import Statement

    slots = _extract_nl_slots(raw_log, horizon)
    start = slots.get("start_step", 0)
    recent = float(ctx[-1])
    ctx_mean = float(ctx.mean())
    ctx_rng = float(ctx.max() - ctx.min())

    if intent in ("LEVEL_SHIFT_DOWN", "LEVEL_SHIFT_UP"):
        sign_word = "negative" if intent == "LEVEL_SHIFT_DOWN" else "positive"
        if use_value_hints:
            if "target_val" in slots:
                tgt = round(slots["target_val"], 4)
                val_phrase = f"with values at exactly {tgt:g} while it lasts" if tgt == 0 else f"with values around {tgt:g} while it lasts"
                hints = (tgt,)
            elif intent == "LEVEL_SHIFT_DOWN" and slots.get("zero_hint"):
                val_phrase = "with values at exactly 0 while it lasts"
                hints = (0.0,)
            elif "pct" in slots:
                frac = slots["pct"] / 100.0
                tgt = round(ctx_mean * (1.0 - frac if intent == "LEVEL_SHIFT_DOWN" else 1.0 + frac), 3)
                val_phrase = f"with values around {tgt:g} while it lasts"
                hints = (tgt,)
            else:
                tgt = 0.0 if intent == "LEVEL_SHIFT_DOWN" else round(ctx_mean * 2.0 if ctx_mean < 5.0 else ctx_mean + 1.5 * ctx_rng, 2)
                val_phrase = f"with values at exactly 0 while it lasts" if tgt == 0.0 else f"with values around {tgt:g} while it lasts"
                hints = (tgt,)
            sent = f"a lasting {sign_word} level shift, occurring at {start} steps into the forecast window, settling at a new baseline going forward, {val_phrase}."
            return Statement(sentence=sent, type="level_shift", episodes=((start, horizon - 1),), value_hints=hints)

        pct_str = f"{slots['pct']:g}%" if "pct" in slots else "100%"
        sent = f"a lasting {sign_word} level shift, occurring at {start} steps into the forecast window, settling at a new baseline going forward, with a height about {pct_str} of its recent level."
        return Statement(sentence=sent, type="level_shift", episodes=((start, horizon - 1),))

    if intent in ("IMPULSE_UP", "IMPULSE_DOWN"):
        sign_word = "positive" if intent == "IMPULSE_UP" else "negative"
        dur = slots.get("duration", 8)
        end = min(horizon - 1, start + dur - 1)
        if use_value_hints:
            if "target_val" in slots:
                est_peak = round(slots["target_val"], 3)
            else:
                delta = 1.5 * ctx_rng * (1.0 if intent == "IMPULSE_UP" else -1.0)
                est_peak = round(recent + delta, 2)
            sent = f"a one-off {sign_word} shock, at {start} steps into the forecast window, decaying exponentially over {dur} steps, with its extreme at about {est_peak:g}."
            return Statement(sentence=sent, type="jump", episodes=((start, end),), value_hints=(est_peak, round(nom_mean, 2)))
        sent = f"a one-off {sign_word} shock, at {start} steps into the forecast window, decaying exponentially over {dur} steps, with a peak height around 1.5 of the context range."
        return Statement(sentence=sent, type="jump", episodes=((start, end),))

    if intent in ("DRIFT_DOWN", "DRIFT_UP"):
        dir_word = "falling" if intent == "DRIFT_DOWN" else "rising"
        dur = slots.get("duration", horizon - start)
        end = min(horizon - 1, start + dur - 1)
        if use_value_hints:
            if "target_val" in slots:
                est_end = round(slots["target_val"], 2)
            elif "pct" in slots:
                frac = slots["pct"] / 100.0
                est_end = round(recent * (1.0 - frac if intent == "DRIFT_DOWN" else 1.0 + frac), 2)
            else:
                est_end = round(recent + (1.5 * ctx_rng * (-1.0 if intent == "DRIFT_DOWN" else 1.0)), 2)
            sent = f"a {dir_word} drift in the mean, beginning at {start} steps into the forecast window, at a steady rate, arriving at about {est_end:g} by its end, ending around {end + 1} steps into the forecast window."
            return Statement(sentence=sent, type="mean_trend", episodes=((start, end),), value_hints=(est_end,))
        sent = f"a {dir_word} drift in the mean, beginning at {start} steps into the forecast window, at a steady rate, ending about 1.5 of the context range {'below' if intent == 'DRIFT_DOWN' else 'above'} its start after {dur} steps."
        return Statement(sentence=sent, type="mean_trend", episodes=((start, end),))

    if intent == "VOLATILITY_UP":
        mult = slots.get("mult", 6.0 if use_value_hints else 4.0)
        sent = f"volatility steps to a noisier level and holds, starting {start} steps into the forecast window, with volatility roughly {mult:.1f}x the baseline."
        return Statement(sentence=sent, type="volatility_regime", episodes=((start, horizon - 1),))

    sent = "volatility steps to a calmer level and holds, starting 0 steps into the forecast window, with volatility roughly 0.8x the baseline."
    return Statement(sentence=sent, type="volatility_regime", episodes=((0, horizon - 1),))


@app.get("/api/steering/presets")
def get_steering_presets():
    _init_engine()
    res_dir = ROOT / "results"
    regime_df = pd.read_csv(res_dir / "chronos3_v1_8regime_study.csv") if (res_dir / "chronos3_v1_8regime_study.csv").exists() else pd.DataFrame()
    stress_df = pd.read_csv(res_dir / "chronos3_false_alarm_stress.csv") if (res_dir / "chronos3_false_alarm_stress.csv").exists() else pd.DataFrame()
    return {
        "presets": STEERING_PRESETS,
        "regime_benchmark": regime_df.to_dict(orient="records") if not regime_df.empty else [],
        "false_alarm_benchmark": stress_df.to_dict(orient="records") if not stress_df.empty else [],
    }


@app.post("/api/steering/run")
def run_steering_pipeline(req: SteeringRequest):
    _init_engine()
    _ensure_chronos()
    from chronos.chronos3.text.translation import ForecastTexts, ItemTranslation

    splits = STATE["splits"]
    ctx_len = STATE["ctx"]
    horizon = STATE["horizon"]
    pipe = STATE["chronos_pipe"]

    if req.fault_id not in STATE["fault_series_phys"]:
        fault_id = 6
    else:
        fault_id = req.fault_id

    if req.sensor in splits.signal_cols:
        sig_idx = splits.signal_cols.index(req.sensor)
        sig_col = req.sensor
    else:
        sig_idx = 0
        sig_col = splits.signal_cols[0]

    sig_meta = next((s for s in STATE["cfg"]["signals"] if s["col"] == sig_col), {"label": sig_col, "quantity": ""})
    phys = STATE["fault_series_phys"][fault_id][:, sig_idx].astype(np.float32)
    t0 = max(ctx_len, min(int(req.cutoff), len(phys) - horizon - 1))
    ctx = phys[t0 - ctx_len : t0]
    fut = phys[t0 : t0 + horizon]
    nom_mean = float(splits.scaler.mean_[sig_idx])

    # Step 1: Route pre-event free prose with Qwen3-Embedding-0.6B (0 MB extra VRAM)
    t_start = time.perf_counter()
    router = _route_operator_log(req.raw_log, req.confidence_margin, req.silence_gate_enabled)

    # Step 2: Translate to official v1 Statement (or Silence Gate)
    stmt = None if router["gated_to_silence"] else _build_v1_statement(
        router["top_intent"], req.raw_log, ctx, nom_mean, horizon, req.use_value_hints
    )

    ts = pd.date_range("2026-01-01 00:00", periods=ctx_len, freq="3min")
    df_in = pd.DataFrame({"item_id": "s0", "timestamp": ts, "target": ctx})

    # Step 3 & 4: Baseline (No Text) + Steered forecast under lock + float32 default dtype
    with CHRONOS_LOCK:
        torch.set_default_dtype(torch.float32)
        pred_l0 = pipe.predict_df(
            df_in, prediction_length=horizon, quantile_levels=[0.1, 0.5, 0.9], text=None, context_upsampling=False
        )
        l0_q10 = pred_l0["0.1"].to_numpy().astype(float)
        l0_q50 = pred_l0["0.5"].to_numpy().astype(float)
        l0_q90 = pred_l0["0.9"].to_numpy().astype(float)

        if stmt is None:
            st_q10, st_q50, st_q90 = l0_q10, l0_q50, l0_q90
        else:
            ft = ForecastTexts(
                freq="3min",
                prediction_length=horizon,
                text_version=1,
                items={"s0": ItemTranslation(cutoff=ts[-1], statements=(stmt,))},
            )
            pred_st = pipe.predict_df(
                df_in, prediction_length=horizon, quantile_levels=[0.1, 0.5, 0.9], text=ft, context_upsampling=False
            )
            st_q10 = pred_st["0.1"].to_numpy().astype(float)
            st_q50 = pred_st["0.5"].to_numpy().astype(float)
            st_q90 = pred_st["0.9"].to_numpy().astype(float)

        raw_q50 = None
        if req.compare_raw_prose and req.raw_log.strip():
            from chronos.chronos3.text.translation import Statement as _Stmt
            raw_ft = ForecastTexts(
                freq="3min",
                prediction_length=horizon,
                text_version=1,
                items={"s0": ItemTranslation(cutoff=ts[-1], statements=(_Stmt(sentence=req.raw_log.strip(), type="other", episodes=((0, horizon - 1),)),))},
            )
            pred_raw = pipe.predict_df(
                df_in, prediction_length=horizon, quantile_levels=[0.1, 0.5, 0.9], text=raw_ft, context_upsampling=False
            )
            raw_q50 = pred_raw["0.5"].to_numpy().astype(float)

    lat_ms = (time.perf_counter() - t_start) * 1000.0
    rmse_l0 = float(np.sqrt(np.mean((fut - l0_q50) ** 2)))
    rmse_st = float(np.sqrt(np.mean((fut - st_q50) ** 2)))
    rmse_delta = (rmse_st - rmse_l0) / max(rmse_l0, 1e-8) * 100.0
    picp_l0 = float(np.mean((fut >= l0_q10) & (fut <= l0_q90)) * 100.0)
    picp_st = float(np.mean((fut >= st_q10) & (fut <= st_q90)) * 100.0)

    rmse_raw = None if raw_q50 is None else float(np.sqrt(np.mean((fut - raw_q50) ** 2)))
    rmse_raw_delta = None if rmse_raw is None else round((rmse_raw - rmse_l0) / max(rmse_l0, 1e-8) * 100.0, 1)

    return {
        "fault_id": fault_id,
        "sensor": sig_col,
        "sensor_label": sig_meta["label"],
        "cutoff": t0,
        "latency_ms": round(lat_ms, 1),
        "router": router,
        "statement": None if stmt is None else {
            "type": stmt.type,
            "sentence": stmt.sentence,
            "episodes": [list(ep) for ep in stmt.episodes],
            "value_hints": list(stmt.value_hints) if stmt.value_hints else [],
        },
        "metrics": {
            "rmse_l0": round(rmse_l0, 4),
            "rmse_steered": round(rmse_st, 4),
            "rmse_delta_pct": round(rmse_delta, 1),
            "rmse_raw": None if rmse_raw is None else round(rmse_raw, 4),
            "rmse_raw_delta_pct": rmse_raw_delta,
            "picp_l0": round(picp_l0, 1),
            "picp_steered": round(picp_st, 1),
        },
        "series": {
            "history": [round(float(x), 4) for x in ctx[-24:]],
            "actual": [round(float(x), 4) for x in fut],
            "l0_q10": [round(float(x), 4) for x in l0_q10],
            "l0_q50": [round(float(x), 4) for x in l0_q50],
            "l0_q90": [round(float(x), 4) for x in l0_q90],
            "st_q10": [round(float(x), 4) for x in st_q10],
            "st_q50": [round(float(x), 4) for x in st_q50],
            "st_q90": [round(float(x), 4) for x in st_q90],
            "raw_q50": None if raw_q50 is None else [round(float(x), 4) for x in raw_q50],
        },
    }


@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket):
    await ws.accept()
    _init_engine()
    cfg_state = {"fault_id": 6, "model": "Chronos-3 + Plant Adapter", "step": 144, "playing": True, "interval": 0.65}

    async def recv_loop():
        while True:
            msg = await ws.receive_json()
            for k in ("fault_id", "model", "step", "playing", "interval"):
                if k in msg:
                    cfg_state[k] = msg[k]

    recv_task = asyncio.create_task(recv_loop())
    try:
        while True:
            snap = compute_snapshot(int(cfg_state["fault_id"]), str(cfg_state["model"]), int(cfg_state["step"]))
            await ws.send_json(snap)
            if cfg_state["playing"]:
                cfg_state["step"] = int(cfg_state["step"]) + 2
                if cfg_state["step"] > 900:
                    cfg_state["step"] = 144
            await asyncio.sleep(max(0.25, float(cfg_state["interval"])))
    except WebSocketDisconnect:
        pass
    finally:
        recv_task.cancel()
