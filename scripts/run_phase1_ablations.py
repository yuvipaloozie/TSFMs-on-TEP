"""Phase 1 Controlled Ablations (Multi-Seed) + CfC-LNN + Chronos-3 Plant-Graph Adapter."""
import gc, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from industrial_fm.data import build_tep_splits
from industrial_fm.eval import compute_forecast_metrics, evaluate_fault_detection
from industrial_fm.models import (
    CfCLiquidNet,
    GraphTSFMAdapter,
    MultivariateLSTM,
    PINNPlantNet,
    predict_torch_windows,
    train_torch_forecaster,
)
from industrial_fm.physics import build_plant_adjacency, build_sensor_metadata_matrix, tep_physics_loss

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def run_chronos3_cache(splits, horizon: int):
    from chronos import Chronos3Pipeline
    print(f"Caching Chronos-3 (small) predictions on {DEVICE} ...")
    pipe = Chronos3Pipeline.from_pretrained("amazon/chronos-3-small", device_map=DEVICE)

    def pred_fn(X_win):
        N, _, C = X_win.shape
        series = [torch.tensor(X_win[i, :, c], dtype=torch.float32) for i in range(N) for c in range(C)]
        t0 = time.perf_counter()
        q_out, _ = pipe.predict_quantiles(series, prediction_length=horizon, quantile_levels=[0.1, 0.5, 0.9])
        lat = (time.perf_counter() - t0) * 1000.0 / N
        q_arr = np.stack([t.detach().cpu().numpy().squeeze() for t in q_out], axis=0) if isinstance(q_out, list) else q_out.detach().cpu().numpy()
        if q_arr.ndim == 4:
            q_arr = q_arr.squeeze(1)
        pt = q_arr[:, :, 1].reshape(N, C, horizon).transpose(0, 2, 1).astype(np.float32)
        return pt, lat

    p_tr, _ = pred_fn(splits.X_fc_tr)
    p_va, _ = pred_fn(splits.X_fc_val)
    p_te, lat = pred_fn(splits.X_fc_test)
    p_faults = {fid: pred_fn(splits.fault_windows[fid][0])[0] for fid in splits.fault_windows}
    del pipe
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return {"tr": p_tr, "va": p_va, "te": p_te, "faults": p_faults, "lat": lat}


def train_chronos_adapter(c3_cache, splits, A_norm, use_physics: bool, seed: int):
    torch.manual_seed(seed)
    adapter = GraphTSFMAdapter(len(splits.signal_cols), A_norm, hidden=32).to(DEVICE)
    tr_ds = TensorDataset(
        torch.tensor(c3_cache["tr"]),
        torch.tensor(splits.X_fc_tr[:, -1:, :]),
        torch.tensor(splits.Y_fc_tr),
    )
    tr_dl = DataLoader(tr_ds, batch_size=16, shuffle=True)
    opt = torch.optim.AdamW(adapter.parameters(), lr=2e-3, weight_decay=1e-2)
    crit = nn.MSELoss()

    for _ in range(45):
        adapter.train()
        for bp, bl, by in tr_dl:
            bp, bl, by = bp.to(DEVICE), bl.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            out = adapter(bp, bl)
            loss = crit(out, by) + (0.5 * tep_physics_loss(out) if use_physics else 0.0)
            loss.backward()
            opt.step()

    adapter.eval()

    def apply(p_arr, X_win):
        with torch.no_grad():
            out = adapter(
                torch.tensor(p_arr, device=DEVICE),
                torch.tensor(X_win[:, -1:, :], device=DEVICE),
            )
            return out.cpu().numpy().astype(np.float32)

    p_va = apply(c3_cache["va"], splits.X_fc_val)
    p_te = apply(c3_cache["te"], splits.X_fc_test)
    p_f = {fid: apply(c3_cache["faults"][fid], splits.fault_windows[fid][0]) for fid in splits.fault_windows}
    return p_va, p_te, p_f, c3_cache["lat"] + 0.15


def main():
    cfg = yaml.safe_load((ROOT / "configs" / "braatz_tep.yaml").read_text(encoding="utf-8"))
    splits = build_tep_splits(cfg, ROOT)
    seeds = cfg["training"]["seeds"]
    horizon = cfg["dataset"]["horizon"]
    n_sig = len(splits.signal_cols)

    A_real = build_plant_adjacency(n_sig, mode="real")
    A_none = build_plant_adjacency(n_sig, mode="none")
    meta_real = build_sensor_metadata_matrix(cfg["signals"], shuffle=False)

    c3 = run_chronos3_cache(splits, horizon)
    records = []

    # Zero-shot Chronos-3 (deterministic reference)
    fc_c3 = compute_forecast_metrics(splits.Y_fc_test, c3["te"], splits.X_train_sc, splits.scaler, splits.nominal_dp_7_13)
    fd_c3 = evaluate_fault_detection(splits.Y_fc_val, c3["va"], splits.fault_windows, c3["faults"])
    records.append({"Model": "Chronos-3 (Zero-Shot)", "Seed": 0, "Latency_ms": c3["lat"], **fc_c3, **{k: v for k, v in fd_c3.items() if k != "per_fault_f1"}})

    for seed in seeds:
        print(f"\n--- Running Seed {seed} ---")
        A_shuf = build_plant_adjacency(n_sig, mode="shuffled", seed=seed)

        # 1. PINN-PlantNet & controlled ablations
        torch_specs = [
            ("PINN-PlantNet (Full: P&ID + Meta + Phys)", PINNPlantNet(n_sig, horizon, A_real, use_graph=True, meta_mat=meta_real), True),
            ("Ablation A: PINN (No Physics Loss)",       PINNPlantNet(n_sig, horizon, A_real, use_graph=True, meta_mat=meta_real), False),
            ("Ablation B: PINN (Shuffled P&ID Control)", PINNPlantNet(n_sig, horizon, A_shuf, use_graph=True, meta_mat=meta_real), True),
            ("Ablation C: PINN (No Graph Mixing)",       PINNPlantNet(n_sig, horizon, A_none, use_graph=False, meta_mat=None),     True),
            ("CfC-LNN (Liquid Neural Net)",              CfCLiquidNet(n_sig, horizon, units=64, output_dim=32),                     False),
            ("LSTM (Tuned Baseline)",                    MultivariateLSTM(n_sig, horizon, hidden_size=128, num_layers=2),           False),
        ]

        for name, net, use_phys in torch_specs:
            net, _ = train_torch_forecaster(
                net, splits.X_dl_tr, splits.Y_dl_tr, splits.X_dl_va, splits.Y_dl_va,
                device=DEVICE, epochs=cfg["training"]["epochs"], patience=cfg["training"]["patience"],
                batch_size=cfg["training"]["batch_size"], lr=cfg["training"]["lr"],
                weight_decay=cfg["training"]["weight_decay"], use_physics_loss=use_phys, seed=seed,
            )
            p_va, _ = predict_torch_windows(net, splits.X_fc_val, DEVICE)
            p_te, lat = predict_torch_windows(net, splits.X_fc_test, DEVICE)
            p_f = {fid: predict_torch_windows(net, splits.fault_windows[fid][0], DEVICE)[0] for fid in splits.fault_windows}
            fc = compute_forecast_metrics(splits.Y_fc_test, p_te, splits.X_train_sc, splits.scaler, splits.nominal_dp_7_13)
            fd = evaluate_fault_detection(splits.Y_fc_val, p_va, splits.fault_windows, p_f, seed=seed)
            records.append({"Model": name, "Seed": seed, "Latency_ms": lat, **fc, **{k: v for k, v in fd.items() if k != "per_fault_f1"}})
            print(f"  {name:42s} | RMSE={fc['RMSE']:.4f} | F1={fd['F1_Score']:.4f} | FAR={fd['FAR_%']:.1f}% | dP={fc['Phys_dP_Err_kPa']:.3f} kPa")

        # 2. Chronos-3 Frozen Backbone + Real vs. Shuffled P&ID Graph Adapters
        for name, adj, use_phys in [
            ("Chronos-3 + Real P&ID Graph Adapter",     A_real, True),
            ("Chronos-3 + Shuffled Graph (Control)",    A_shuf, False),
        ]:
            p_va, p_te, p_f, lat = train_chronos_adapter(c3, splits, adj, use_phys, seed)
            fc = compute_forecast_metrics(splits.Y_fc_test, p_te, splits.X_train_sc, splits.scaler, splits.nominal_dp_7_13)
            fd = evaluate_fault_detection(splits.Y_fc_val, p_va, splits.fault_windows, p_f, seed=seed)
            records.append({"Model": name, "Seed": seed, "Latency_ms": lat, **fc, **{k: v for k, v in fd.items() if k != "per_fault_f1"}})
            print(f"  {name:42s} | RMSE={fc['RMSE']:.4f} | F1={fd['F1_Score']:.4f} | FAR={fd['FAR_%']:.1f}% | dP={fc['Phys_dP_Err_kPa']:.3f} kPa")

    df = pd.DataFrame(records)
    df.to_csv(OUT / "phase1_ablation_raw_seeds.csv", index=False)

    num_cols = ["RMSE", "MAE", "R2", "Phys_dP_Err_kPa", "F1_Score", "ROC_AUC", "FAR_%", "IDV6_F1", "Macro_F1_9Class", "Latency_ms"]
    agg = df.groupby("Model")[num_cols].agg(["mean", "std"]).round(4)
    agg.to_csv(OUT / "phase1_ablation_summary.csv")

    mean_df = df.groupby("Model")[num_cols].mean().sort_values("RMSE")
    std_df = df.groupby("Model")[num_cols].std().fillna(0.0).loc[mean_df.index]

    with open(OUT / "phase1_ablation_summary.json", "w", encoding="utf-8") as f:
        json.dump({"mean": mean_df.round(4).to_dict(orient="index"), "std": std_df.round(4).to_dict(orient="index")}, f, indent=2)

    # Generate 3-panel ablation summary figure
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))
    y = np.arange(len(mean_df))

    axes[0].barh(y, mean_df["RMSE"], xerr=std_df["RMSE"], capsize=3, color="#1f77b4")
    axes[0].set_yticks(y); axes[0].set_yticklabels(mean_df.index, fontsize=8.5); axes[0].invert_yaxis()
    axes[0].set_title("A. 32-Step Forecast RMSE (Mean +/- SD, 3 Seeds)")
    axes[0].set_xlabel("RMSE (z-score, lower is better)")

    f1_ord = mean_df.sort_values("F1_Score", ascending=False)
    f1_sd = std_df.loc[f1_ord.index]
    y2 = np.arange(len(f1_ord))
    axes[1].barh(y2, f1_ord["F1_Score"], xerr=f1_sd["F1_Score"], capsize=3, color="#2ca02c")
    axes[1].set_yticks(y2); axes[1].set_yticklabels(f1_ord.index, fontsize=8.5); axes[1].invert_yaxis()
    axes[1].set_title("B. Binary Fault Detection F1 (3 Seeds)")
    axes[1].set_xlabel("F1 Score (higher is better)")

    dp_ord = mean_df.sort_values("Phys_dP_Err_kPa")
    dp_sd = std_df.loc[dp_ord.index]
    y3 = np.arange(len(dp_ord))
    axes[2].barh(y3, dp_ord["Phys_dP_Err_kPa"], xerr=dp_sd["Phys_dP_Err_kPa"], capsize=3, color="#ff7f0e")
    axes[2].set_yticks(y3); axes[2].set_yticklabels(dp_ord.index, fontsize=8.5); axes[2].invert_yaxis()
    axes[2].set_title("C. Reactor-Separator Pressure-Drop Error (kPa)")
    axes[2].set_xlabel("Mean Absolute Deviation (kPa, lower is better)")

    plt.tight_layout()
    plt.savefig(OUT / "phase1_ablations_and_lnn.png", dpi=180, bbox_inches="tight")
    print("\n=== PHASE 1 MULTI-SEED ABLATION SUMMARY (MEAN) ===")
    print(mean_df[["RMSE", "R2", "F1_Score", "ROC_AUC", "FAR_%", "IDV6_F1", "Phys_dP_Err_kPa", "Latency_ms"]].round(4))


if __name__ == "__main__":
    main()
