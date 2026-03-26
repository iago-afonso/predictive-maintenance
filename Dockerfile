# Multi-stage build keeps the final image lean.
# Stage 1 installs dependencies; Stage 2 copies only what is needed to serve.

# ----------------------------
# Stage 1 — dependency install
# ----------------------------
FROM python:3.11-slim AS builder

WORKDIR /install

COPY api/requirements.txt .
RUN pip install --no-cache-dir --prefix=/install/deps -r requirements.txt


# ----------------------------
# Stage 2 — runtime image
# ----------------------------
FROM python:3.11-slim

WORKDIR /app

# Copy installed packages from the builder stage
COPY --from=builder /install/deps /usr/local

# Copy only what the API needs at runtime:
#   models/  — ONNX model + scaler
#   api/     — FastAPI application
COPY models/lstm_rul125.onnx  models/lstm_rul125.onnx
COPY models/scaler_fd001.pkl  models/scaler_fd001.pkl
COPY api/                     api/

EXPOSE 8000

# Run as a non-root user for security
RUN adduser --disabled-password --gecos "" appuser
USER appuser

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
