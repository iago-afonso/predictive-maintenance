"""
LSTM model for RUL regression.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """Stacked LSTM followed by a two-layer fully-connected head.

    Architecture
    ------------
    Input  : (batch, seq_len, input_size)
    LSTM   : num_layers stacked, with dropout between layers
    FC head: Linear(hidden_size → 32) → ReLU → Linear(32 → 1)
    Output : (batch, 1)  — predicted RUL

    Parameters
    ----------
    input_size:
        Number of input features per time step.
    hidden_size:
        Number of LSTM hidden units.
    num_layers:
        Number of stacked LSTM layers.
    dropout:
        Dropout probability applied between LSTM layers (ignored when
        num_layers == 1, as PyTorch raises a warning in that case).
    """

    def __init__(
        self,
        input_size: int = 15,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            # Dropout only applies between layers; disable for single-layer models
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : Tensor of shape (batch, seq_len, input_size)

        Returns
        -------
        Tensor of shape (batch, 1)
        """
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # take the last time step's hidden state
        return self.fc(out)
