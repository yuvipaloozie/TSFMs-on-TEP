"""Modular PyTorch architectures: PINN-PlantNet, CfC-LNN, MultivariateLSTM, and Frozen-TSFM Adapters."""
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from ncps.torch import CfC
from ncps.wirings import AutoNCP

from industrial_fm.physics import tep_physics_loss


class PINNPlantNet(nn.Module):
    """Physics-informed spatiotemporal plant network with P&ID graph mixing and setpoint decay."""

    def __init__(
        self,
        n_features: int,
        horizon: int,
        A_norm: np.ndarray,
        hidden: int = 64,
        dropout: float = 0.15,
        use_graph: bool = True,
        meta_mat: np.ndarray | None = None,
    ):
        super().__init__()
        self.horizon = horizon
        self.n_features = n_features
        self.use_graph = use_graph
        self.register_buffer("A_norm", torch.tensor(A_norm, dtype=torch.float32))

        if meta_mat is not None:
            self.register_buffer("meta_mat", torch.tensor(meta_mat, dtype=torch.float32))
            self.meta_proj = nn.Linear(meta_mat.shape[1], 1)
        else:
            self.meta_mat = None
            self.meta_proj = None

        if use_graph:
            self.graph_w = nn.Linear(n_features, n_features, bias=False)
            self.graph_gate = nn.Parameter(torch.tensor(0.3))
        else:
            self.graph_w = None
            self.graph_gate = None
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=4, dilation=2),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden + n_features),
            nn.Linear(hidden + n_features, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, horizon * n_features),
        )
        self.decay_logit = nn.Parameter(torch.zeros(n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x
        if self.meta_proj is not None:
            # Broadcast learned scalar sensor-role bias across time steps
            bias = self.meta_proj(self.meta_mat).view(1, 1, self.n_features)
            x_in = x_in + 0.1 * bias
        if self.use_graph:
            g = torch.matmul(x_in, self.A_norm.T)
            x_in = x_in + torch.sigmoid(self.graph_gate) * self.graph_w(g)

        c_out = self.conv(x_in.transpose(1, 2)).transpose(1, 2)
        h_last = self.gru(c_out)[0][:, -1, :]
        last_val = x[:, -1, :]
        delta = self.head(torch.cat([h_last, last_val], dim=-1)).view(-1, self.horizon, self.n_features)

        steps = torch.arange(1, self.horizon + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        decay = torch.exp(-torch.nn.functional.softplus(self.decay_logit).view(1, 1, -1) * steps / 16.0)
        return last_val.unsqueeze(1) * decay + delta


class CfCLiquidNet(nn.Module):
    """Closed-Form Continuous-Time (CfC) Liquid Neural Network with AutoNCP wiring."""

    def __init__(self, n_features: int, horizon: int, units: int = 64, output_dim: int = 32, dropout: float = 0.15):
        super().__init__()
        self.horizon = horizon
        self.n_features = n_features
        wiring = AutoNCP(units=units, output_size=output_dim)
        self.cfc = CfC(input_size=n_features, units=wiring, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(output_dim + n_features),
            nn.Linear(output_dim + n_features, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, horizon * n_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.cfc(x)
        h_last = out[:, -1, :]
        last_val = x[:, -1, :]
        delta = self.head(torch.cat([h_last, last_val], dim=-1)).view(-1, self.horizon, self.n_features)
        return last_val.unsqueeze(1) + delta


class MultivariateLSTM(nn.Module):
    def __init__(self, n_features: int, horizon: int, hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.horizon = horizon
        self.n_features = n_features
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, horizon * n_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).view(-1, self.horizon, self.n_features)


class GraphTSFMAdapter(nn.Module):
    """Lightweight plant-graph residual adapter on top of a frozen TSFM's zero-shot forecast."""

    def __init__(self, n_features: int, A_norm: np.ndarray, hidden: int = 32):
        super().__init__()
        self.register_buffer("A_norm", torch.tensor(A_norm, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(2 * n_features, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, n_features),
        )
        # Initialize near zero so adaptation starts at the frozen TSFM forecast
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, tsfm_pred: torch.Tensor, last_obs: torch.Tensor) -> torch.Tensor:
        # tsfm_pred: (B, H, C), last_obs: (B, 1, C)
        g_pred = torch.matmul(tsfm_pred, self.A_norm.T)
        last_rep = last_obs.expand_as(tsfm_pred)
        return tsfm_pred + self.net(torch.cat([g_pred, last_rep], dim=-1))


def train_torch_forecaster(
    model: nn.Module,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
    device: str,
    epochs: int = 65,
    patience: int = 12,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 2e-4,
    use_physics_loss: bool = False,
    seed: int = 42,
):
    torch.manual_seed(seed)
    model = model.to(device)
    tr_dl = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(Y_tr)), batch_size=batch_size, shuffle=True)
    va_x, va_y = torch.tensor(X_va, device=device), torch.tensor(Y_va, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=6, factor=0.5)
    crit = nn.MSELoss()

    best_val, best_state, stale = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        for bx, by in tr_dl:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            pred = model(bx)
            loss = crit(pred, by) + (tep_physics_loss(pred) if use_physics_loss else 0.0)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = crit(model(va_x), va_y).item()
        sched.step(vloss)
        if vloss < best_val - 1e-5:
            best_val = vloss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, float(best_val)


def predict_torch_windows(model: nn.Module, X_win: np.ndarray, device: str):
    bx = torch.tensor(X_win, dtype=torch.float32, device=device)
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        pt = model(bx).cpu().numpy().astype(np.float32)
    lat_ms = (time.perf_counter() - t0) * 1000.0 / len(X_win)
    return pt, lat_ms
