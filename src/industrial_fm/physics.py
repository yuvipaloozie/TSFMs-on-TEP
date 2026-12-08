"""TEP P&ID plant topology graph, sensor metadata embeddings, and physical losses."""
import numpy as np
import torch

# Directed/undirected physical connections across [X1, X7, X9, X11, X13, X16, X18, X20]
TEP_PLANT_EDGES = [
    (0, 1), (0, 2),          # A Feed -> Reactor P, T
    (1, 2), (1, 4), (2, 3),  # Reactor <-> Separator
    (3, 4), (4, 5), (3, 6),  # Separator -> Stripper
    (4, 7), (7, 1),          # Separator -> Recycle Compressor -> Reactor
    (5, 6),                  # Stripper P <-> T
]


def build_plant_adjacency(n_signals: int = 8, mode: str = "real", seed: int = 42) -> np.ndarray:
    """Builds symmetrically normalized adjacency A_norm for ablation modes:
    - 'real': actual TEP P&ID equipment topology
    - 'shuffled': random node permutation of the real graph (same degree distribution!)
    - 'none': identity matrix (no cross-sensor graph mixing)
    """
    if mode == "none":
        return np.eye(n_signals, dtype=np.float32)

    A = np.eye(n_signals, dtype=np.float32)
    for u, v in TEP_PLANT_EDGES:
        A[u, v] = 1.0
        A[v, u] = 1.0

    if mode == "shuffled":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_signals)
        # Ensure permutation actually changes the topology
        if np.array_equal(perm, np.arange(n_signals)):
            perm = np.roll(perm, 1)
        A = A[np.ix_(perm, perm)]
    elif mode != "real":
        raise ValueError(f"Unknown graph mode: {mode}")

    deg_inv_sqrt = np.diag(1.0 / np.sqrt(A.sum(axis=1)))
    return (deg_inv_sqrt @ A @ deg_inv_sqrt).astype(np.float32)


def build_sensor_metadata_matrix(signals_cfg: list[dict], shuffle: bool = False, seed: int = 42) -> np.ndarray:
    """One-hot engineering metadata per sensor: [unit_op, physical_quantity, loop_role]."""
    unit_ops = sorted({s["unit_op"] for s in signals_cfg})
    quantities = sorted({s["quantity"] for s in signals_cfg})
    roles = sorted({s["role"] for s in signals_cfg})

    rows = []
    for s in signals_cfg:
        vec = (
            [1.0 if s["unit_op"] == u else 0.0 for u in unit_ops]
            + [1.0 if s["quantity"] == q else 0.0 for q in quantities]
            + [1.0 if s["role"] == r else 0.0 for r in roles]
        )
        rows.append(vec)
    mat = np.asarray(rows, dtype=np.float32)
    if shuffle:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(mat))
        if np.array_equal(perm, np.arange(len(mat))):
            perm = np.roll(perm, 1)
        mat = mat[perm]
    return mat


def tep_physics_loss(pred: torch.Tensor, w_press: float = 0.15, w_inertia: float = 0.10, w_pid: float = 0.05) -> torch.Tensor:
    """Soft physics regularization in standardized z-score space:
    - Vapor-train pressure coupling (Reactor X7, Separator X13, Stripper X16)
    - First-order inertia smoothness on slow thermal/pressure channels
    - Closed-loop PID setpoint prior on Reactor Temp (X9)
    """
    loss_press = torch.mean((pred[:, :, 1] - pred[:, :, 4]) ** 2) + 0.5 * torch.mean((pred[:, :, 1] - pred[:, :, 5]) ** 2)
    slow_diff = pred[:, 1:, [1, 4, 5, 6, 7]] - pred[:, :-1, [1, 4, 5, 6, 7]]
    loss_inertia = torch.mean(slow_diff ** 2)
    loss_pid = torch.mean(pred[:, :, 2] ** 2)
    return w_press * loss_press + w_inertia * loss_inertia + w_pid * loss_pid


def pressure_drop_violation_kpa(pred_sc: np.ndarray, scaler, nominal_dp_7_13: float) -> float:
    """Mean absolute deviation (kPa) of predicted Reactor-Separator pressure drop from nominal."""
    phys = scaler.inverse_transform(pred_sc.reshape(-1, pred_sc.shape[-1]))
    dp_pred = phys[:, 1] - phys[:, 4]
    return float(np.mean(np.abs(dp_pred - nominal_dp_7_13)))
