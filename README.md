# Predictive Maintenance — RUL Prediction with LSTM

A portfolio project demonstrating an end-to-end machine learning pipeline for
**Remaining Useful Life (RUL) prediction** of aircraft turbofan engines, using
the [NASA CMAPSS dataset](https://www.nasa.gov/intelligent-systems-division/).

---

## Problem Statement

Predictive maintenance aims to forecast equipment failures *before* they occur,
minimising unplanned downtime and maintenance costs. In this project, we build a
deep-learning model that predicts how many operational cycles an engine has left
before failure, given its recent sensor readings.

---

## Dataset — CMAPSS FD001

| Property | Value |
|---|---|
| Source | NASA Ames Prognostics Data Repository |
| Sub-dataset | FD001 |
| Engines (train) | 100 |
| Engines (test) | 100 |
| Operating conditions | 1 (sea level) |
| Fault modes | 1 (HPC degradation) |
| Sensors | 21 (6 constant, 15 informative) |

Each row is one operating cycle of one engine. Training sequences run from a
healthy state until failure; test sequences end *before* failure and the true
RUL values are provided in a separate file for evaluation.

---

## Project Structure

```
predictive-maintenance/
├── data/
│   ├── raw/cmapss/          # Original NASA CMAPSS files (not tracked in git)
│   ├── interim/             # Parquet files with RUL column added
│   └── processed/           # NumPy arrays ready for training
│
├── models/                  # Saved weights (.pth), scaler (.pkl), ONNX model
├── results/                 # Experiment metadata (JSON) and plots (PNG)
│
├── notebooks/
│   ├── 01_eda_fd001.ipynb                # Exploratory Data Analysis
│   ├── 02_preprocessing_lstm_fd001.ipynb  # Feature engineering & sequence generation
│   ├── 03_lstm_model_fd001.ipynb          # LSTM training — no RUL cap
│   ├── 04_rul_cap_125.ipynb               # LSTM training — RUL cap = 125
│   └── 05_test_evaluation.ipynb           # Official test-set evaluation & analysis
│
├── src/
│   ├── data/dataset.py      # load_cmapss, add_rul, create_sequences, CMAPSSDataset
│   ├── models/lstm.py       # LSTMModel (PyTorch nn.Module)
│   ├── training/trainer.py  # train_model with early stopping & LR scheduling
│   └── evaluation/metrics.py# rmse, mae, nasa_score
│
├── api/
│   ├── main.py              # FastAPI application (routes)
│   ├── predictor.py         # ONNX inference — no PyTorch at serving time
│   ├── schemas.py           # Pydantic request / response models
│   └── requirements.txt     # Minimal API dependencies
│
├── scripts/
│   └── export_onnx.py       # Converts lstm_rul125.pth → lstm_rul125.onnx
│
├── Dockerfile               # Multi-stage build for the API image
├── docker-compose.yml
├── .gitignore
└── README.md
```

---

## Methodology

### 1. Exploratory Data Analysis (`01`)
- Distribution of engine lifetimes and RUL
- Per-sensor standard deviation to identify constant/uninformative signals
- Time-series degradation plots showing sensor drift towards failure

### 2. Preprocessing (`02`)
- Drop 6 constant sensors (near-zero variance)
- Per-engine train/val split (80/20) — avoids data leakage
- MinMaxScaler fitted **only** on the training split
- Sliding window of 30 cycles to create fixed-length sequences
- Two dataset variants: uncapped RUL and RUL capped at 125

### 3. Model Architecture

```
Input (batch, 30, 15)
    ↓
Stacked LSTM  [hidden=64, layers=2, dropout=0.3]
    ↓
Last hidden state  (batch, 64)
    ↓
Linear(64 → 32) → ReLU → Linear(32 → 1)
    ↓
Predicted RUL  (batch, 1)
```

### 4. Training
- Loss: MSE
- Optimiser: Adam (lr = 0.001)
- LR scheduler: ReduceLROnPlateau (patience = 5, factor = 0.5)
- Early stopping: patience = 10 epochs
- Best weights restored automatically

### 5. Evaluation (`05`)
- Official CMAPSS test set with ground-truth RUL labels
- Metrics: RMSE, MAE, NASA asymmetric score
- Comparison against a **mean-prediction baseline**
- Prediction vs. ground-truth scatter and residual plots

---

## Results — FD001

| Model | Val RMSE | Test RMSE | Test MAE | NASA Score |
|---|---|---|---|---|
| Mean baseline | — | 52.62 | — | — |
| LSTM (no cap) | 31.09 | — | — | — |
| **LSTM (cap=125)** | **13.29** | **14.97** | **11.09** | **390.59** |

**Key insight:** capping the RUL target at 125 dramatically improves
performance (RMSE drops from 32 to 13) because it removes uninformative
labels from the healthy phase of the engine's life, forcing the model to focus
on the degradation regime.

---

## REST API

The trained model is served as a REST API built with **FastAPI** and
**ONNX Runtime** (no PyTorch required at inference time).

### Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `POST` | `/predict` | Predict RUL for a single engine |

`POST /predict` accepts a JSON body with exactly **30 consecutive sensor
readings** (one per cycle, oldest → newest) and returns:

```json
{
  "engine_id": "engine_042",
  "rul_predicted": 47.3,
  "status": "Degrading"
}
```

Health thresholds: **Healthy** (RUL > 50) · **Degrading** (20 < RUL ≤ 50) · **Critical** (RUL ≤ 20)

Interactive docs are auto-generated at `http://localhost:8000/docs`.

---

## Getting Started

### Data download

The CMAPSS dataset is **not included** in this repository due to its size.
Download it from the
[NASA Prognostics Data Repository](https://data.nasa.gov/dataset/C-MAPSS-Aircraft-Engine-Simulator-Data/xaut-bemq)
and extract the contents into `data/raw/cmapss/`.

### Training pipeline

```bash
# 1. Create and activate the ML environment
conda create -n predictive-maintenance-ml python=3.11
conda activate predictive-maintenance-ml
pip install -r requirements.txt

# 2. Run notebooks in order (01 → 05)
jupyter notebook notebooks/
```

Each notebook imports reusable functions from `src/`. Running them in sequence
produces the trained model weights and the ONNX export automatically.

### Run the API locally

```bash
# 3. Export the model to ONNX (run once, in the ML environment)
python scripts/export_onnx.py

# 4. Start the API server
conda activate predictive-maintenance-api
pip install -r api/requirements.txt
uvicorn api.main:app --reload --port 8000
```

### Run the API with Docker

```bash
# Build and start
docker compose up --build

# The API is available at http://localhost:8000
# Interactive docs at  http://localhost:8000/docs
```

---

## References

- Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). *Damage Propagation
  Modeling for Aircraft Engine Run-to-Failure Simulation*. PHM08.
- [CMAPSS dataset — NASA](https://www.nasa.gov/intelligent-systems-division/)
