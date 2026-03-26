"""
Evaluation metrics for RUL prediction.
"""

from __future__ import annotations

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """NASA asymmetric scoring function for RUL prediction.

    The function penalises *late* predictions (positive error, i.e. the model
    thinks the engine still has time when it doesn't) more heavily than *early*
    ones (negative error, conservative estimates).

    .. math::
        s = \\sum_i
        \\begin{cases}
            e^{-d/13} - 1 & d < 0 \\\\
            e^{d/10} - 1  & d \\geq 0
        \\end{cases}

    where :math:`d = \\hat{y}_i - y_i`.

    Lower scores are better; a perfect predictor scores 0.

    Reference
    ---------
    Saxena et al. (2008). Damage Propagation Modeling for Aircraft Engine
    Run-to-Failure Simulation. PHM08.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    diff = y_pred - y_true

    score = np.where(
        diff < 0,
        np.exp(-diff / 13.0) - 1,
        np.exp(diff / 10.0) - 1,
    )
    return float(np.sum(score))
