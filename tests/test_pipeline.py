"""Pytest verification suite: leakage checks, graph controls, model contracts, and physics loss."""
from pathlib import Path
import numpy as np
import torch
import yaml

from industrial_fm.data import build_tep_splits
from industrial_fm.models import CfCLiquidNet, GraphTSFMAdapter, MultivariateLSTM, PINNPlantNet
from industrial_fm.physics import build_plant_adjacency, build_sensor_metadata_matrix, tep_physics_loss

ROOT = Path(__file__).resolve().parents[1]


def _load_cfg():
    return yaml.safe_load((ROOT / "configs" / "braatz_tep.yaml").read_text(encoding="utf-8"))


def test_leakage_free_scaler_and_splits():
    cfg = _load_cfg()
    splits = build_tep_splits(cfg, ROOT)
    # Scaler must be fit strictly on d00 (mean ~ 0, std ~ 1 on X_train_sc)
    assert np.allclose(splits.X_train_sc.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(splits.X_train_sc.std(axis=0), 1.0, atol=1e-5)
    # Chronological val/test sizes must sum to 960 (d00_te length)
    assert len(splits.X_val_sc) == 320
    assert len(splits.X_test_sc) == 640
    # Contiguous non-overlapping fault blocks cover exactly 26 * 32 = 832 steps (t=128..959)
    Xw, Yw, idxs = splits.fault_windows[6]
    assert Xw.shape == (26, 128, 8)
    assert Yw.shape == (26, 32, 8)
    assert np.all(np.diff(idxs) == 32)


def test_plant_graph_modes_and_shuffled_control():
    A_real = build_plant_adjacency(8, mode="real")
    A_shuf = build_plant_adjacency(8, mode="shuffled", seed=42)
    A_none = build_plant_adjacency(8, mode="none")

    assert A_real.shape == (8, 8)
    assert np.allclose(A_real, A_real.T, atol=1e-6)
    assert np.allclose(A_none, np.eye(8), atol=1e-6)
    # Shuffled control must actually differ from real topology while preserving total degree weight
    assert not np.allclose(A_real, A_shuf)
    assert np.isclose(A_real.sum(), A_shuf.sum(), atol=1e-5)


def test_sensor_metadata_and_shuffle():
    cfg = _load_cfg()
    m_real = build_sensor_metadata_matrix(cfg["signals"], shuffle=False)
    m_shuf = build_sensor_metadata_matrix(cfg["signals"], shuffle=True, seed=42)
    assert m_real.shape[0] == 8
    assert not np.allclose(m_real, m_shuf)


def test_models_forward_and_physics_loss_gradients():
    x = torch.randn(4, 128, 8)
    A_real = build_plant_adjacency(8, mode="real")

    for model in [
        PINNPlantNet(8, 32, A_real, use_graph=True),
        PINNPlantNet(8, 32, A_real, use_graph=False),
        CfCLiquidNet(8, 32),
        MultivariateLSTM(8, 32),
    ]:
        out = model(x)
        assert out.shape == (4, 32, 8)
        loss = out.pow(2).mean() + tep_physics_loss(out)
        loss.backward()
        assert all(p.grad is not None for p in model.parameters() if p.requires_grad)

    # Adapter starts identically at frozen TSFM forecast
    adapter = GraphTSFMAdapter(8, A_real)
    tsfm_pred = torch.randn(4, 32, 8)
    assert torch.allclose(adapter(tsfm_pred, x[:, -1:, :]), tsfm_pred, atol=1e-6)
