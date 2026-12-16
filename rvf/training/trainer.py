"""Training loop + small prespecified hyperparameter grid (proposal 4.3).

Loss space follows `GridConfig.target_space`:
  * "raw": MSE on sigma30 (old behavior; softplus output).
  * "log": MSE on log-sigma, prediction exp'd back before RMSPE.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from ..eval.metrics import rmspe
from ..models.mlp import VolMLP
from ..utils.seeding import set_seed


@dataclass
class GridConfig:
    learning_rates: tuple[float, ...] = (1e-2, 1e-3)
    max_epochs: int = 200
    patience: int = 20
    batch_size: int = 256
    hidden: tuple[int, ...] = (64, 32)
    weight_decay: float = 1e-5
    dropout: float = 0.0
    output: str = "softplus"
    target_space: str = "raw"
    log_sigma_min: float = -9.5
    log_sigma_max: float = -4.0


@dataclass
class FitResult:
    model: VolMLP
    val_rmspe: float
    lr: float
    epochs_run: int
    history: list[float] = field(default_factory=list)


def _to_tensor(X: np.ndarray, y: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    return (torch.as_tensor(X, dtype=torch.float32),
            torch.as_tensor(y, dtype=torch.float32))


def _loss_and_sigma(model: VolMLP, X: torch.Tensor, y: torch.Tensor,
                    target_space: str) -> tuple[torch.Tensor, torch.Tensor]:
    out = model(X)
    if target_space == "log":
        y_log = torch.log(y + 1e-8).clamp(min=model.log_sigma_min, max=model.log_sigma_max)
        pred = out.clamp(min=model.log_sigma_min, max=model.log_sigma_max)
        loss = nn.functional.mse_loss(pred, y_log)
        pred_sigma = torch.exp(pred)
    else:
        loss = nn.functional.mse_loss(out, y)
        pred_sigma = out
    return loss, pred_sigma


def train_model(X_tr, y_tr, X_va, y_va, *, lr: float, grid: GridConfig,
                seed: int = 0, init_state: dict | None = None,
                output_only: bool = False) -> FitResult:
    set_seed(seed)
    n_features = X_tr.shape[1]
    model = VolMLP(n_features, hidden=grid.hidden, dropout=grid.dropout,
                   output=grid.output, target_space=grid.target_space,
                   log_sigma_min=grid.log_sigma_min,
                   log_sigma_max=grid.log_sigma_max)
    if init_state is not None:
        model.load_state_dict(init_state)
    elif grid.target_space == "log":
        # Initialise the head bias at the median log-label so the initial
        # prediction is exp(median) ~ label scale, not exp(0)=1. Without this,
        # small fractions never reach the label range within max_epochs.
        import torch as _torch
        with _torch.no_grad():
            y_log_med = float(_torch.log(_torch.as_tensor(y_tr, dtype=_torch.float32) + 1e-8).median())
            y_log_med = max(model.log_sigma_min, min(model.log_sigma_max, y_log_med))
            model.head.bias.fill_(y_log_med)
    if output_only:
        model.freeze_body()
        params = model.output_only_params()
    else:
        model.unfreeze_all()
        params = model.parameters()

    opt = torch.optim.Adam(params, lr=lr, weight_decay=grid.weight_decay)
    Xtr, ytr = _to_tensor(X_tr, y_tr)
    Xva, yva = _to_tensor(X_va, y_va)
    n = Xtr.shape[0]

    best_val = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    best_epoch = 0
    history: list[float] = []
    rng = np.random.default_rng(seed)

    for epoch in range(1, grid.max_epochs + 1):
        model.train()
        perm = rng.permutation(n)
        for i in range(0, n, grid.batch_size):
            idx = perm[i:i + grid.batch_size]
            opt.zero_grad()
            loss, _ = _loss_and_sigma(model, Xtr[idx], ytr[idx], grid.target_space)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            if Xva.shape[0]:
                vloss, _ = _loss_and_sigma(model, Xva, yva, grid.target_space)
                vloss = float(vloss)
            else:
                vloss = float("inf")
        history.append(vloss)
        if vloss < best_val - 1e-9:
            best_val = vloss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        elif epoch - best_epoch >= grid.patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        if Xva.shape[0]:
            _, vpred = _loss_and_sigma(model, Xva, yva, grid.target_space)
            vpred_np = vpred.numpy()
        else:
            vpred_np = np.array([])
    val_metric = rmspe(y_va, vpred_np).rmspe if Xva.shape[0] else float("nan")
    return FitResult(model, val_metric, lr, best_epoch, history)


def select_and_train(X_tr, y_tr, X_va, y_va, *, grid: GridConfig, seed: int = 0,
                     init_state: dict | None = None, output_only: bool = False
                     ) -> FitResult:
    best: FitResult | None = None
    for lr in grid.learning_rates:
        res = train_model(X_tr, y_tr, X_va, y_va, lr=lr, grid=grid, seed=seed,
                          init_state=init_state, output_only=output_only)
        if best is None or (np.isfinite(res.val_rmspe)
                            and res.val_rmspe < best.val_rmspe):
            best = res
    assert best is not None
    return best


@torch.no_grad()
def predict(model: VolMLP, X: np.ndarray) -> np.ndarray:
    model.eval()
    if X.shape[0] == 0:
        return np.array([])
    return model.predict_sigma(torch.as_tensor(X, dtype=torch.float32)).numpy()
