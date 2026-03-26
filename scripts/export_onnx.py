"""
Export the trained LSTM model to ONNX format.

Run this script once from the project root using the ML environment:
    conda run -n predictive-maintenance-ml python scripts/export_onnx.py

The exported model (models/lstm_rul125.onnx) can then be loaded by
onnxruntime without requiring PyTorch in the serving environment.
"""

import sys
from pathlib import Path

import torch

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import LSTMModel

# ---------------------------------------------------------------------------
# Configuration (must match the training setup in notebook 04)
# ---------------------------------------------------------------------------
INPUT_SIZE  = 15   # number of sensor features after dropping constant sensors
HIDDEN_SIZE = 64
NUM_LAYERS  = 2
DROPOUT     = 0.3
WINDOW_SIZE = 30   # sequence length

WEIGHTS_PATH = Path("models/lstm_rul125.pth")
ONNX_PATH    = Path("models/lstm_rul125.onnx")

# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
model = LSTMModel(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, DROPOUT)
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
model.eval()

# ---------------------------------------------------------------------------
# Export to ONNX
# ---------------------------------------------------------------------------
# Dummy input: (batch=1, seq_len=30, features=15)
dummy_input = torch.randn(1, WINDOW_SIZE, INPUT_SIZE)

torch.onnx.export(
    model,
    dummy_input,
    str(ONNX_PATH),
    input_names=["sensor_window"],
    output_names=["rul_prediction"],
    dynamic_axes={
        "sensor_window":  {0: "batch_size"},  # variable batch size
        "rul_prediction": {0: "batch_size"},
    },
    opset_version=17,
)

print(f"Model exported to {ONNX_PATH}")
print(f"Input  : sensor_window  — shape (batch, {WINDOW_SIZE}, {INPUT_SIZE})")
print(f"Output : rul_prediction — shape (batch, 1)")
