# AI-Powered Predictive Maintenance for Industrial Equipment

[![CI](https://github.com/X-MOSAB/predictive-maintenance-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/X-MOSAB/predictive-maintenance-mlops/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Alexandria National University · AI Platforms — Project 8**  
> End-to-end Predictive Maintenance & MLOps system on the official **NASA C-MAPSS (`FD001`)** turbofan degradation dataset.  
> Predicts whether an engine will fail within **N = 30 cycles**, served via **FastAPI**, replayed by a **live simulator**, visualized in **Streamlit**, tracked in **MLflow**, monitored for **PSI/KS drift**, and containerized with **Docker Compose**.

---

## Architecture

```mermaid
flowchart LR
    RAW["NASA C-MAPSS FD001"] --> SPLIT["Unit-Level GroupKFold\n(No Leakage)"]
    SPLIT --> FEAT["Causal Feature Pipeline\n(286 Features, t' <= t)"]
    FEAT --> TRAIN["LR · RF · XGBoost ·\nPyTorch LSTM · Ensemble"]
    TRAIN --> MLF["MLflow Tracking\n& Model Registry"]
    MLF --> API["FastAPI Service\n(/health /model-info\n/predict /predict/batch)"]
    SIM["Test Engine Simulator"] --> API
    API --> UI["Streamlit Dashboard\n(Sensors, Risk, Alerts)"]
    API --> MON["Monitoring\n(JSONL + PSI / KS Drift)"]
    MON --> RET["Automated Retraining\n& Rollback"]
```

---

## Real Results (NASA C-MAPSS FD001 — Data Version `ae9e90404ec8fea1`)

Explicit cost assumption: **$C_{\text{FN}} = 10$, $C_{\text{FP}} = 1$** (missed failure is 10× costlier than a false alarm). Decision thresholds tuned strictly on **5-fold `GroupKFold` CV** before touching the official NASA test set.

### Held-Out Official NASA Test Set (`test_FD001.txt`, 100 Unseen Engines)

| Model | Threshold | All-Cycles Recall | All-Cycles Precision | All-Cycles F1 | ROC-AUC | PR-AUC | Total Cost | Last-100 Recall | Last-100 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (Champion)** | `0.095` | **`0.9759`** | **`0.6680`** | **`0.7931`** | **`0.9985`** | **`0.9499`** | **`241.0`** | **`1.0000`** | **`0.9434`** |
| Ensemble (`0.15 LR + 0.35 RF + 0.50 XGB`) | `0.195` | `0.9669` | `0.6524` | `0.7791` | `0.9982` | `0.9436` | `281.0` | `1.0000` | `0.9434` |
| XGBoost (`depth=4, lr=0.05, n=220`) | `0.095` | `0.9669` | `0.6161` | `0.7526` | `0.9979` | `0.9354` | `310.0` | `1.0000` | `0.9434` |
| Random Forest (`depth=16, leaf=4`) | `0.180` | `0.9729` | `0.5820` | `0.7283` | `0.9971` | `0.9049` | `322.0` | `1.0000` | `0.9434` |
| PyTorch LSTM (`window=30`) | `0.360` | `0.9699` | `0.5802` | `0.7260` | `0.9973` | `0.9172` | `333.0` | `1.0000` | `0.9434` |

- **Error Analysis (Champion):** Only `8` FN out of `332` positive cycles (**100%** at `RUL >= 20`, median `30.0`). On the `100` last-observed engines: **0 missed failures (`100%` Recall)**. Out of `161` FP, **96.9%** occurred at `RUL <= 50`.

---

## Quick Start (Reproduce From Scratch)

### 1. Setup & Download Data
```bash
git clone https://github.com/X-MOSAB/predictive-maintenance-mlops.git
cd predictive-maintenance-mlops
python -m pip install -r requirements.txt
python scripts/download_data.py --output-dir data/raw --subsets FD001
```

### 2. Run EDA, Feature Ablation & Training
```bash
python scripts/run_eda.py
python scripts/run_feature_ablation.py
python scripts/train_and_evaluate.py
python -m pytest -v
```

### 3. Start API, Dashboard & MLflow (Docker Compose)
```bash
docker-compose up --build
```
- **FastAPI Docs:** http://localhost:8000/docs
- **Streamlit Dashboard:** http://localhost:8501
- **MLflow UI:** http://localhost:5000

### 4. Replay Held-Out Test Engines Into the API
```bash
python simulator/replay.py --api-url http://localhost:8000 --units 24 31 49 81 --step 5 --delay 0.05
```

### 5. Drift Check & Automated Retraining
```bash
python scripts/retrain.py --check-drift-only
python scripts/retrain.py --force
python scripts/retrain.py --rollback
```

---

## API Examples

- `GET /health`
  ```json
  {"status": "ok", "model_loaded": true, "model_name": "logistic_regression", "model_version": "v1"}
  ```
- `POST /predict` (accepts chronological observed cycles for an engine unit):
  ```json
  {
    "unit_id": 31,
    "cycle": 196,
    "window_length": 196,
    "failure_probability": 1.0,
    "risk_level": "HIGH",
    "alert_flag": true,
    "predicted_label": 1,
    "threshold_used": 0.095,
    "model_name": "logistic_regression",
    "model_version": "v1",
    "latency_ms": 29.195
  }
  ```
- Also supports `GET /model-info` and `POST /predict/batch`.

---

## Project Structure

```text
predictive-maintenance-mlops/
├── .github/workflows/ci.yml   # GitHub Actions CI
├── api/                       # FastAPI service & Pydantic schemas
├── configs/config.yaml        # Central configuration
├── dashboard/app.py           # Streamlit monitoring & alert dashboard
├── docs/                      # Proposal, architecture, data dict, slides, demo script, task split
├── models/                    # Local saved champion bundle (git-ignored)
├── notebooks/                 # 01_data_eda .. 05_api_demo (all executed, import from src/)
├── reports/                   # Evaluation, MLOps & final reports + figures
├── scripts/                   # download_data, run_eda, ablation, train_and_evaluate, retrain
├── simulator/replay.py        # Cycle-by-cycle test engine replay client
├── src/                       # Reusable modules: data, features, training, inference, monitoring
└── tests/test_pipeline.py     # pytest unit & leakage-prevention tests
```

---

## Key Limitations

1. **No vibration or humidity sensors:** NASA C-MAPSS simulates turbofan thermal, pressure, speed, bleed, and flow channels only.
2. **Single operating condition (`FD001`):** Extending to multi-regime `FD002`–`FD004` is future work.
3. **Class prevalence shift:** Official test set is truncated (`2.53%` positive vs `15.03%` in train), lowering all-cycles precision relative to CV.
4. **Simulated cost matrix:** Relative `10:1` FN:FP cost should be calibrated to real plant downtime costs before production deployment.

---

## Documentation Links

- [Project Proposal](docs/project_proposal.md)
- [Data & Preprocessing Documentation](docs/data_and_preprocessing.md)
- [System Architecture](docs/architecture.md)
- [Evaluation Report](reports/evaluation_report.md)
- [MLOps Report](reports/mlops_report.md)
- [Final Report & Acceptance Checklist](reports/final_report.md)
- [Business Stakeholder Slides](docs/presentation_slides.md)
- [Live Demo Script](docs/demo_script.md)
- [2-Person Task Split](docs/task_split.md)

## Team
- **Mosab** ([GitHub: @X-MOSAB](https://github.com/X-MOSAB)) & Teammate — Alexandria National University (AI Platforms)
