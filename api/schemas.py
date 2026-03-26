"""
Pydantic schemas for the Predictive Maintenance API.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field


# Ordered list of the 15 sensor features used by the model.
# This order must match the column order used when the scaler was fitted
# (see notebook 02 and src/data/dataset.py: FEATURE_COLUMNS).
FEATURE_ORDER = [
    "sensor_2", "sensor_3", "sensor_4", "sensor_6", "sensor_7",
    "sensor_8", "sensor_9", "sensor_11", "sensor_12", "sensor_13",
    "sensor_14", "sensor_15", "sensor_17", "sensor_20", "sensor_21",
]


class SensorReading(BaseModel):
    """Sensor measurements for a single engine cycle."""

    sensor_2:  float = Field(..., description="Fan inlet temperature (°R)")
    sensor_3:  float = Field(..., description="LPC outlet temperature (°R)")
    sensor_4:  float = Field(..., description="HPC outlet temperature (°R)")
    sensor_6:  float = Field(..., description="Total temperature at LPT outlet (°R)")
    sensor_7:  float = Field(..., description="Fan inlet pressure (psia)")
    sensor_8:  float = Field(..., description="Total pressure in bypass duct (psia)")
    sensor_9:  float = Field(..., description="Total pressure at HPC outlet (psia)")
    sensor_11: float = Field(..., description="Static pressure at HPC outlet (psia)")
    sensor_12: float = Field(..., description="Fuel flow ratio (pps/psia)")
    sensor_13: float = Field(..., description="Corrected fan speed (rpm)")
    sensor_14: float = Field(..., description="Corrected core speed (rpm)")
    sensor_15: float = Field(..., description="Bypass ratio")
    sensor_17: float = Field(..., description="Bleed enthalpy")
    sensor_20: float = Field(..., description="HPT coolant bleed (lbm/s)")
    sensor_21: float = Field(..., description="LPT coolant bleed (lbm/s)")

    def to_list(self) -> list[float]:
        """Return sensor values in the order expected by the model."""
        return [getattr(self, col) for col in FEATURE_ORDER]


class PredictionRequest(BaseModel):
    """Request body for /predict.

    Send the last 30 cycles of sensor readings for one engine.
    The model uses a sliding window of 30 cycles as input.
    """

    engine_id: str | None = Field(
        default=None,
        description="Optional identifier for the engine being evaluated.",
        examples=["engine_042"],
    )
    readings: Annotated[
        list[SensorReading],
        Field(
            min_length=30,
            max_length=30,
            description="Exactly 30 consecutive sensor readings, ordered oldest → newest.",
        ),
    ]


class PredictionResponse(BaseModel):
    """Response body for /predict."""

    engine_id: str | None = Field(
        default=None,
        description="Echoes the engine_id from the request, if provided.",
    )
    rul_predicted: float = Field(
        ...,
        description="Predicted Remaining Useful Life in engine cycles.",
        examples=[47.3],
    )
    status: str = Field(
        ...,
        description="Health classification based on predicted RUL.",
        examples=["Degrading"],
    )

    @staticmethod
    def classify(rul: float) -> str:
        if rul > 50:
            return "Healthy"
        if rul > 20:
            return "Degrading"
        return "Critical"
