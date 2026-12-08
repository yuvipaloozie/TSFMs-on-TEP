"""Evaluation metrics for forecasting, binary fault detection, and 9-class fault classification."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from industrial_fm.physics import pressure_drop_violation_kpa


def compute_forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray, train_series: np.ndarray, scaler, nominal_dp: float) -> dict:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    naive_scale = float(np.mean(np.abs(np.diff(train_series, axis=0)))) + 1e-8
    mase = mae / naive_scale
    r2 = float(1.0 - np.sum(err ** 2) / (np.sum((y_true - np.mean(y_true)) ** 2) + 1e-8))
    dp_err = pressure_drop_violation_kpa(y_pred, scaler, nominal_dp)
    return {"MAE": mae, "RMSE": rmse, "MASE": mase, "R2": r2, "Phys_dP_Err_kPa": dp_err}


def _smooth_l2(z_err: np.ndarray) -> np.ndarray:
    raw = np.sqrt(np.mean(z_err ** 2, axis=1))
    return pd.Series(raw).rolling(3, min_periods=1).mean().values


def evaluate_fault_detection(
    y_val_true: np.ndarray,
    y_val_pred: np.ndarray,
    fault_windows: dict,
    fault_preds: dict,
    context_len: int = 128,
    fault_onset: int = 160,
    seed: int = 42,
) -> dict:
    """Calibrates threshold strictly on unseen VAL_NORM (99th pct), evaluates binary + 9-class."""
    flatten = lambda a: a.reshape(-1, a.shape[-1])
    val_err = flatten(y_val_true - y_val_pred)
    mu, sd = val_err.mean(axis=0), val_err.std(axis=0) + 1e-6
    tau = float(np.percentile(_smooth_l2((val_err - mu) / sd), 99.0))

    onset_idx = fault_onset - context_len
    n_eval = flatten(fault_windows[1][1]).shape[0]
    y_true_fault = np.zeros(n_eval, dtype=int)
    y_true_fault[onset_idx:] = 1

    z0 = (flatten(fault_windows[0][1] - fault_preds[0]) - mu) / sd
    s0 = _smooth_l2(z0)
    far = float(np.mean(s0 > tau) * 100.0)

    yt_all, sc_all, yp_all = [np.zeros_like(s0, dtype=int)], [s0], [(s0 > tau).astype(int)]
    per_fault_f1, delays, res_cache = {}, [], {0: z0}

    for fid in sorted(k for k in fault_windows if k != 0):
        zf = (flatten(fault_windows[fid][1] - fault_preds[fid]) - mu) / sd
        res_cache[fid] = zf
        sf = _smooth_l2(zf)
        yp = (sf > tau).astype(int)
        per_fault_f1[f"IDV({fid})"] = float(f1_score(y_true_fault, yp, zero_division=0))
        alarms = np.where(yp[onset_idx:] == 1)[0]
        delays.append(int(alarms[0]) if len(alarms) else 800)
        yt_all.append(y_true_fault)
        sc_all.append(sf)
        yp_all.append(yp)

    yt, sc, yp = np.concatenate(yt_all), np.concatenate(sc_all), np.concatenate(yp_all)

    # 9-class chronological 50/50 split on post-fault residual signatures
    Xtr, ytr, Xte, yte = [], [], [], []
    for fid, mat in res_cache.items():
        seg = mat[onset_idx:]
        df_r = pd.DataFrame(seg)
        feats = np.hstack([seg, np.abs(seg), df_r.rolling(8, min_periods=1).mean().values, df_r.rolling(8, min_periods=1).std().fillna(0).values])
        mid = len(feats) // 2
        Xtr.append(feats[:mid]); ytr.append(np.full(mid, fid))
        Xte.append(feats[mid:]); yte.append(np.full(len(feats) - mid, fid))
    clf = RandomForestClassifier(n_estimators=120, max_depth=12, random_state=seed, n_jobs=-1)
    clf.fit(np.vstack(Xtr), np.concatenate(ytr))
    yp_mc = clf.predict(np.vstack(Xte))

    return {
        "F1_Score": float(f1_score(yt, yp, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(yt, sc)),
        "PR_AUC": float(average_precision_score(yt, sc)),
        "Precision": float(precision_score(yt, yp, zero_division=0)),
        "Recall_FDR": float(recall_score(yt, yp, zero_division=0)),
        "FAR_%": far,
        "Mean_Delay_Steps": float(np.mean(delays)),
        "Macro_F1_9Class": float(f1_score(np.concatenate(yte), yp_mc, average="macro")),
        "Balanced_Acc_9Class": float(balanced_accuracy_score(np.concatenate(yte), yp_mc)),
        "IDV6_F1": per_fault_f1.get("IDV(6)", np.nan),
        "per_fault_f1": per_fault_f1,
    }
