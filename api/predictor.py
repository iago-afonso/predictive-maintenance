"""
ONNX-based inference class for RUL prediction.

Loads the exported ONNX model and the MinMaxScaler fitted in notebook 02.
PyTorch is NOT required at inference time.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import onnxruntime as ort


class RULPredictor:
    """Wraps the ONNX session and the pre-fitted scaler.

    Parameters
    ----------
    model_path:
        Path to the exported ONNX file (models/lstm_rul125.onnx).
    scaler_path:
        Path to the joblib-serialised MinMaxScaler (models/scaler_fd001.pkl).
    """

    def __init__(self, model_path: str | Path, scaler_path: str | Path) -> None:
        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3  # suppress verbose ONNX logs

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.scaler = joblib.load(scaler_path)
        # Feature names the scaler was fitted on (from notebook 02)
        self._feature_names: list[str] = list(self.scaler.feature_names_in_)

    def predict(self, readings: list[list[float]]) -> float:
        """Run inference on a (30 × 15) sensor window.

        Parameters
        ----------
        readings:
            List of 30 rows, each containing 15 sensor values in the order
            defined by FEATURE_ORDER in schemas.py.

        Returns
        -------
        Predicted RUL (cycles), clipped to [0, ∞).
        """
        # Scale using the training statistics (must mirror notebook 02).
        # Pass a DataFrame with feature names to avoid sklearn warnings.
        X = pd.DataFrame(readings, columns=self._feature_names)
        X_scaled = self.scaler.transform(X).astype(np.float32)

        # Add batch dimension: (1, 30, 15)
        X_input = X_scaled[np.newaxis, ...]

        rul = self.session.run(None, {self.input_name: X_input})[0]  # (1, 1)
        return float(np.clip(rul[0, 0], 0.0, None))
