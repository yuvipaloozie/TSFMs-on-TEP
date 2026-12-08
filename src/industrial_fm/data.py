"""Leakage-free Tennessee Eastman Process (TEP) data loading and windowing."""
from dataclasses import dataclass
from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE_URL = "https://raw.githubusercontent.com/camaramm/tennessee-eastman-profBraatz/master"
COL_NAMES = [f"XMEAS_{i}" for i in range(1, 42)] + [f"XMV_{i}" for i in range(1, 12)]


@dataclass
class TEPSplits:
    signal_cols: list[str]
    scaler: StandardScaler
    nominal_dp_7_13: float
    train_df: pd.DataFrame
    X_train_sc: np.ndarray
    X_val_sc: np.ndarray
    X_test_sc: np.ndarray
    X_fc_tr: np.ndarray
    Y_fc_tr: np.ndarray
    X_fc_val: np.ndarray
    Y_fc_val: np.ndarray
    X_fc_test: np.ndarray
    Y_fc_test: np.ndarray
    idx_fc_test: np.ndarray
    X_dl_tr: np.ndarray
    Y_dl_tr: np.ndarray
    X_dl_va: np.ndarray
    Y_dl_va: np.ndarray
    fault_windows: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]


def load_tep_dat(raw_dir: Path, filename: str) -> pd.DataFrame:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / filename
    if not path.exists():
        urllib.request.urlretrieve(f"{BASE_URL}/{filename}", path)
    arr = np.loadtxt(path)
    # Braatz d00.dat is stored transposed as (52, 500)
    if arr.shape[0] == 52 and arr.shape[1] != 52:
        arr = arr.T
    if arr.shape[1] != 52:
        raise ValueError(f"Expected 52 columns in {filename}, got {arr.shape}")
    return pd.DataFrame(arr, columns=COL_NAMES)


def make_windows(data_sc: np.ndarray, context_len: int, horizon: int, stride: int):
    xs, ys, idxs = [], [], []
    for start in range(0, len(data_sc) - context_len - horizon + 1, stride):
        xs.append(data_sc[start : start + context_len])
        ys.append(data_sc[start + context_len : start + context_len + horizon])
        idxs.append(start + context_len)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32), np.asarray(idxs, dtype=int)


def build_tep_splits(cfg: dict, project_root: Path) -> TEPSplits:
    ds = cfg["dataset"]
    raw_dir = project_root / ds["raw_dir"]
    signal_cols = [s["col"] for s in cfg["signals"]]
    ctx, hor = int(ds["context_len"]), int(ds["horizon"])
    val_len = int(ds["val_split_len"])

    df_train = load_tep_dat(raw_dir, "d00.dat")[signal_cols].copy()
    df_d00_te = load_tep_dat(raw_dir, "d00_te.dat")[signal_cols].copy()
    df_val = df_d00_te.iloc[:val_len].reset_index(drop=True)
    df_test = df_d00_te.iloc[val_len:].reset_index(drop=True)

    # Fit scaler strictly on fault-free training data (d00)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(df_train.values).astype(np.float32)
    X_val_sc = scaler.transform(df_val.values).astype(np.float32)
    X_test_sc = scaler.transform(df_test.values).astype(np.float32)

    X_fc_tr, Y_fc_tr, _ = make_windows(X_train_sc, ctx, hor, stride=8)
    X_fc_val, Y_fc_val, _ = make_windows(X_val_sc, ctx, hor, stride=int(ds["test_stride"]))
    X_fc_test, Y_fc_test, idx_fc_test = make_windows(X_test_sc, ctx, hor, stride=int(ds["test_stride"]))

    X_dl_tr, Y_dl_tr, _ = make_windows(X_train_sc, ctx, hor, stride=int(ds["train_stride"]))
    X_dl_va, Y_dl_va, _ = make_windows(X_val_sc, ctx, hor, stride=int(ds["val_stride"]))

    fault_windows = {}
    for fid_raw, meta in cfg["faults"].items():
        fid = int(fid_raw)
        df_f = load_tep_dat(raw_dir, f"{meta['prefix']}_te.dat")[signal_cols]
        arr_sc = scaler.transform(df_f.values).astype(np.float32)
        fault_windows[fid] = make_windows(arr_sc, ctx, hor, stride=hor)

    nominal_dp = float(np.mean(df_train["XMEAS_7"].values - df_train["XMEAS_13"].values))

    return TEPSplits(
        signal_cols=signal_cols,
        scaler=scaler,
        nominal_dp_7_13=nominal_dp,
        train_df=df_train,
        X_train_sc=X_train_sc,
        X_val_sc=X_val_sc,
        X_test_sc=X_test_sc,
        X_fc_tr=X_fc_tr,
        Y_fc_tr=Y_fc_tr,
        X_fc_val=X_fc_val,
        Y_fc_val=Y_fc_val,
        X_fc_test=X_fc_test,
        Y_fc_test=Y_fc_test,
        idx_fc_test=idx_fc_test,
        X_dl_tr=X_dl_tr,
        Y_dl_tr=Y_dl_tr,
        X_dl_va=X_dl_va,
        Y_dl_va=Y_dl_va,
        fault_windows=fault_windows,
    )
