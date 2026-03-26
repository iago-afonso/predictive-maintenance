"""
Training loop with early stopping, LR scheduling, and history tracking.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epochs: int = 50,
    patience: int = 10,
    scheduler: object | None = None,
) -> dict[str, list[float]]:
    """Train a regression model and return the loss/metric history.

    Features
    --------
    - Tracks train loss and validation RMSE every epoch.
    - Saves the best model weights (lowest val RMSE) via deep copy.
    - Applies early stopping after `patience` epochs without improvement.
    - Optionally steps a ReduceLROnPlateau scheduler each epoch.

    Parameters
    ----------
    model:
        PyTorch model to train (moved to `device` by the caller).
    train_loader:
        DataLoader for training sequences.
    val_loader:
        DataLoader for validation sequences.
    optimizer:
        Optimiser instance (e.g. Adam).
    criterion:
        Loss function (e.g. MSELoss).
    device:
        torch.device to run computations on.
    epochs:
        Maximum number of training epochs.
    patience:
        Number of epochs to wait for improvement before stopping early.
    scheduler:
        Optional LR scheduler. If provided, ``scheduler.step(val_rmse)``
        is called at the end of each epoch (compatible with
        ``ReduceLROnPlateau``).

    Returns
    -------
    history : dict with keys ``'train_loss'`` and ``'val_rmse'``,
              each containing a list of per-epoch values.
    """
    history: dict[str, list[float]] = {"train_loss": [], "val_rmse": []}
    best_rmse = float("inf")
    best_weights = None
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        # ------------------------------------------------------------------ #
        # Training step
        # ------------------------------------------------------------------ #
        model.train()
        running_loss = 0.0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * X_batch.size(0)

        epoch_train_loss = running_loss / len(train_loader.dataset)

        # ------------------------------------------------------------------ #
        # Validation step
        # ------------------------------------------------------------------ #
        model.eval()
        val_preds: list[np.ndarray] = []
        val_true: list[np.ndarray] = []

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                val_preds.append(model(X_batch).cpu().numpy())
                val_true.append(y_batch.numpy())

        val_preds_arr = np.vstack(val_preds)
        val_true_arr = np.vstack(val_true)
        epoch_rmse = float(np.sqrt(mean_squared_error(val_true_arr, val_preds_arr)))

        # Step the LR scheduler (ReduceLROnPlateau watches the metric)
        if scheduler is not None:
            scheduler.step(epoch_rmse)

        history["train_loss"].append(epoch_train_loss)
        history["val_rmse"].append(epoch_rmse)

        improved = epoch_rmse < best_rmse
        marker = " *" if improved else ""
        print(
            f"Epoch {epoch:>3}/{epochs} | "
            f"Train Loss: {epoch_train_loss:>9.4f} | "
            f"Val RMSE: {epoch_rmse:.4f}{marker}"
        )

        # ------------------------------------------------------------------ #
        # Early stopping
        # ------------------------------------------------------------------ #
        if improved:
            best_rmse = epoch_rmse
            best_weights = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(
                    f"\nEarly stopping triggered at epoch {epoch}. "
                    f"Best Val RMSE: {best_rmse:.4f}"
                )
                break

    # Restore the weights from the best epoch
    if best_weights is not None:
        model.load_state_dict(best_weights)
        print(f"\nRestored best weights (Val RMSE = {best_rmse:.4f}).")

    return history
