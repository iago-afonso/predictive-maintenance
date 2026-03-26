"""
Predictive Maintenance REST API

Serves RUL (Remaining Useful Life) predictions for turbofan engines using
a pre-trained LSTM model exported to ONNX format.

Run with:
    cd <project_root>
    conda activate predictive-maintenance-api
    uvicorn api.main:app --reload --port 8000

Interactive docs: http://localhost:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from .predictor import RULPredictor
from .schemas import PredictionRequest, PredictionResponse

# ---------------------------------------------------------------------------
# Paths (resolved relative to the project root, one level above api/)
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).parent.parent
_MODEL_PATH  = _ROOT / "models" / "lstm_rul125.onnx"
_SCALER_PATH = _ROOT / "models" / "scaler_fd001.pkl"

# ---------------------------------------------------------------------------
# Application lifespan: load model once at startup
# ---------------------------------------------------------------------------
predictor: RULPredictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    if not _MODEL_PATH.exists():
        raise RuntimeError(
            f"ONNX model not found at {_MODEL_PATH}. "
            "Run scripts/export_onnx.py first."
        )
    if not _SCALER_PATH.exists():
        raise RuntimeError(
            f"Scaler not found at {_SCALER_PATH}. "
            "Run notebook 02 first."
        )
    predictor = RULPredictor(_MODEL_PATH, _SCALER_PATH)
    print(f"Model loaded from {_MODEL_PATH}")
    yield
    predictor = None


app = FastAPI(
    title="Predictive Maintenance API",
    description=(
        "Predicts the Remaining Useful Life (RUL) of turbofan engines "
        "using an LSTM model trained on the NASA CMAPSS FD001 dataset."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health", tags=["Monitoring"])
def health() -> dict:
    """Liveness check. Returns 200 when the service is ready."""
    return {"status": "ok", "model": "lstm_rul125.onnx"}


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Inference"],
    summary="Predict RUL for a single engine",
)
def predict(request: PredictionRequest) -> PredictionResponse:
    """
    Predict the Remaining Useful Life (RUL) for a turbofan engine.

    Send the **last 30 cycles** of sensor readings (oldest → newest).
    The model applies the same MinMaxScaler used during training, then
    runs inference via ONNX Runtime — no PyTorch required at serving time.

    **Health thresholds**
    - `Healthy`   : RUL > 50 cycles
    - `Degrading` : 20 < RUL ≤ 50 cycles
    - `Critical`  : RUL ≤ 20 cycles
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    readings = [r.to_list() for r in request.readings]
    rul = predictor.predict(readings)

    return PredictionResponse(
        engine_id=request.engine_id,
        rul_predicted=round(rul, 2),
        status=PredictionResponse.classify(rul),
    )
