"""Quick smoke test for the ONNX predictor (no server required)."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from api.predictor import RULPredictor

pred = RULPredictor("models/lstm_rul125.onnx", "models/scaler_fd001.pkl")

dummy = np.zeros((30, 15), dtype="float32").tolist()
rul = pred.predict(dummy)
print(f"Smoke test OK — predicted RUL: {rul:.2f}")
