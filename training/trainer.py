"""Reproducible PyTorch trainer with early stopping and best-checkpoint restoration."""

from __future__ import annotations

import copy
import random
from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from training.dataset import PairedObservationDataset
from training.losses import MaskedMultiTaskLoss, MultiTaskLossWeights
from training.model import ActivationChoice, MultiTaskRouterNet


@dataclass
class TrainingConfig:
    seed: int = 42
    learning_rate: float = 0.001
    weight_decay: float = 1e-3
    batch_size: int = 32
    max_epochs: int = 100
    early_stopping_patience: int = 15
    grad_clip_norm: float = 1.0
    proj_dim: int = 64
    hidden1: int = 64
    hidden2: int = 32
    dropout: float = 0.1
    activation: ActivationChoice = "gelu"
    use_layernorm: bool = True
    use_fc2: bool = True
    use_end_to_end_quality: bool = True
    loss_weights: MultiTaskLossWeights = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.loss_weights is None:
            self.loss_weights = MultiTaskLossWeights()


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _extract_quality_targets(
    ds: PairedObservationDataset, use_end_to_end: bool
) -> tuple[np.ndarray, np.ndarray]:
    if use_end_to_end:
        y = np.where(ds.end_to_end_mask, ds.y_end_to_end_success, 0.0).astype(np.float32)
        m = np.asarray(ds.end_to_end_mask, dtype=bool)
    else:
        y = np.where(ds.quality_mask, ds.y_quality, 0.0).astype(np.float32)
        m = np.asarray(ds.quality_mask, dtype=bool)
    return y, m


def _make_loader(
    X: np.ndarray,
    ds: PairedObservationDataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
    use_end_to_end_quality: bool,
) -> DataLoader[tuple[torch.Tensor, ...]]:
    yq, mq = _extract_quality_targets(ds, use_end_to_end_quality)
    yl = np.where(ds.latency_mask, ds.y_log_latency, 0.0).astype(np.float32)
    ml = np.asarray(ds.latency_mask, dtype=bool)
    ym = np.where(ds.memory_mask, ds.y_memory_mb, 0.0).astype(np.float32)
    mm = np.asarray(ds.memory_mask, dtype=bool)

    tensor_ds = TensorDataset(
        torch.from_numpy(np.asarray(X, dtype=np.float32)),
        torch.from_numpy(yq),
        torch.from_numpy(mq),
        torch.from_numpy(yl),
        torch.from_numpy(ml),
        torch.from_numpy(ym),
        torch.from_numpy(mm),
    )
    gen = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        tensor_ds,
        batch_size=max(1, min(batch_size, len(tensor_ds))),
        shuffle=shuffle,
        generator=gen,
    )


def _evaluate_epoch(
    model: MultiTaskRouterNet,
    criterion: MaskedMultiTaskLoss,
    X: np.ndarray,
    ds: PairedObservationDataset,
    use_end_to_end_quality: bool,
) -> dict[str, Any]:
    model.eval()
    yq, mq = _extract_quality_targets(ds, use_end_to_end_quality)
    yl = np.where(ds.latency_mask, ds.y_log_latency, 0.0).astype(np.float32)
    ml = np.asarray(ds.latency_mask, dtype=bool)
    ym = np.where(ds.memory_mask, ds.y_memory_mb, 0.0).astype(np.float32)
    mm = np.asarray(ds.memory_mask, dtype=bool)

    with torch.no_grad():
        tx = torch.from_numpy(np.asarray(X, dtype=np.float32))
        q_logit, log_lat, mem_mb = model(tx)
        loss, breakdown = criterion(
            q_logit,
            log_lat,
            mem_mb,
            torch.from_numpy(yq),
            torch.from_numpy(mq),
            torch.from_numpy(yl),
            torch.from_numpy(ml),
            torch.from_numpy(ym),
            torch.from_numpy(mm),
        )
        probs = torch.sigmoid(q_logit).cpu().numpy()

    roc_auc: Optional[float] = None
    acc: Optional[float] = None
    if np.any(mq):
        y_eval = yq[mq].astype(int)
        p_eval = probs[mq]
        acc = float(accuracy_score(y_eval, (p_eval >= 0.5).astype(int)))
        if len(np.unique(y_eval)) >= 2:
            roc_auc = float(roc_auc_score(y_eval, p_eval))

    return {
        **breakdown,
        "loss": float(loss.item()),
        "accuracy": acc,
        "roc_auc": roc_auc,
        "q_logits": q_logit.cpu().numpy(),
        "probs": probs,
        "pred_log_latency": log_lat.cpu().numpy(),
        "pred_memory_mb": mem_mb.cpu().numpy(),
    }


def train_multitask_router(
    X_train: np.ndarray,
    train_ds: PairedObservationDataset,
    X_val: np.ndarray,
    val_ds: PairedObservationDataset,
    config: TrainingConfig,
) -> dict[str, Any]:
    """Train MultiTaskRouterNet with early stopping and return best model + history."""
    set_deterministic_seed(config.seed)
    input_dim = int(X_train.shape[1])

    # Derive target standardization offsets & scales strictly from training split
    valid_lat = train_ds.y_log_latency[train_ds.latency_mask]
    lat_off = float(np.mean(valid_lat)) if valid_lat.size > 0 else 0.0
    lat_sc = float(np.std(valid_lat)) if valid_lat.size > 1 else 1.0
    if lat_sc < 1e-4:
        lat_sc = 1.0

    valid_mem = train_ds.y_memory_mb[train_ds.memory_mask]
    mem_off = float(np.mean(valid_mem)) if valid_mem.size > 0 else 0.0
    mem_sc = float(np.std(valid_mem)) if valid_mem.size > 1 else 500.0
    if mem_sc < 1.0:
        mem_sc = 500.0

    model = MultiTaskRouterNet(
        input_dim=input_dim,
        proj_dim=config.proj_dim,
        hidden1=config.hidden1,
        hidden2=config.hidden2,
        dropout=config.dropout,
        activation=config.activation,
        use_layernorm=config.use_layernorm,
        use_fc2=config.use_fc2,
        lat_offset=lat_off,
        lat_scale=lat_sc,
        mem_offset=mem_off,
        mem_scale=mem_sc,
    )
    eff_weights = MultiTaskLossWeights(
        quality=config.loss_weights.quality,
        latency=config.loss_weights.latency,
        memory=config.loss_weights.memory,
        latency_offset=lat_off,
        latency_scale=lat_sc,
        memory_offset_mb=mem_off,
        memory_scale_mb=mem_sc,
        huber_beta_latency=config.loss_weights.huber_beta_latency,
        huber_beta_memory_scaled=config.loss_weights.huber_beta_memory_scaled,
    )
    criterion = MaskedMultiTaskLoss(eff_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    train_loader = _make_loader(
        X_train,
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        seed=config.seed,
        use_end_to_end_quality=config.use_end_to_end_quality,
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    patience_left = config.early_stopping_patience
    history: list[dict[str, Any]] = []

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        batch_losses: list[dict[str, float]] = []
        for bx, byq, bmq, byl, bml, bym, bmm in train_loader:
            optimizer.zero_grad()
            q_logit, pred_log_lat, pred_mem = model(bx)
            loss, bkd = criterion(q_logit, pred_log_lat, pred_mem, byq, bmq, byl, bml, bym, bmm)
            loss.backward()
            if config.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()
            batch_losses.append(bkd)

        train_eval = {
            k: float(np.mean([b[k] for b in batch_losses]))
            for k in ("loss_total", "loss_quality", "loss_latency", "loss_memory")
        }
        val_eval = _evaluate_epoch(
            model, criterion, X_val, val_ds, config.use_end_to_end_quality
        )

        record = {
            "epoch": epoch,
            "train_loss": train_eval["loss_total"],
            "train_loss_quality": train_eval["loss_quality"],
            "train_loss_latency": train_eval["loss_latency"],
            "train_loss_memory": train_eval["loss_memory"],
            "val_loss": val_eval["loss_total"],
            "val_loss_quality": val_eval["loss_quality"],
            "val_loss_latency": val_eval["loss_latency"],
            "val_loss_memory": val_eval["loss_memory"],
            "val_accuracy": val_eval["accuracy"],
            "val_roc_auc": val_eval["roc_auc"],
        }
        history.append(record)

        if val_eval["loss_total"] < best_val_loss - 1e-5:
            best_val_loss = float(val_eval["loss_total"])
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_left = config.early_stopping_patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    model.load_state_dict(best_state)
    final_train = _evaluate_epoch(
        model, criterion, X_train, train_ds, config.use_end_to_end_quality
    )
    final_val = _evaluate_epoch(
        model, criterion, X_val, val_ds, config.use_end_to_end_quality
    )

    return {
        "model": model,
        "config": asdict(config),
        "param_counts": model.count_parameters(),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "epochs_trained": len(history),
        "history": history,
        "train_predictions": final_train,
        "val_predictions": final_val,
    }
