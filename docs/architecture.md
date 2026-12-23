# System Architecture

This document describes the end-to-end architecture for Project 8: **AI-Powered Predictive Maintenance for Industrial Equipment**.

```mermaid
flowchart LR
    subgraph Data["1. Data Layer"]
        RAW["NASA C-MAPSS FD001\n(train / test / RUL)"]
        VAL["Unit-Level Split\n(GroupKFold, Causal)"]
    end

    subgraph Pipeline["2. Reusable ML Pipeline (src/)"]
        PREP["Preprocessing Pipeline\n(Imputer + Scaler)"]
        FEAT["Causal Feature Engineering\n(Rolling, EMA, Trend, FFT)"]
        TRAIN["Training & Tuning\n(LR, RF, XGB, LSTM, Ensemble)"]
    end

    subgraph MLOps["3. MLOps & Registry"]
        MLF["MLflow Tracking\n& Model Registry\n(Champion / Challenger)"]
        MON["Monitoring & Drift\n(PSI / KS + Latency Logs)"]
        RET["Automated Retraining\n& Rollback Script"]
    end

    subgraph Serving["4. Serving & Live Demo"]
        SIM["Engine Stream Simulator\n(Cycle-by-Cycle Replay)"]
        API["FastAPI Service\n(/health, /model-info,\n/predict, /predict/batch)"]
        UI["Streamlit Dashboard\n(Sensors, Risk, Alerts)"]
    end

    RAW --> VAL --> PREP --> FEAT --> TRAIN
    TRAIN --> MLF
    MLF --> API
    SIM -->|"Recent Cycle Window"| API
    API -->|"Prob, Risk, Alert"| UI
    API -->|"Prediction & Latency Logs"| MON
    MON -->|"Drift / Perf Drop"| RET
    RET --> TRAIN
```

## Component Responsibilities

| Component | Directory | Responsibility |
|---|---|---|
| Data loading & splitting | `src/data/` | Download/load C-MAPSS, label binary target (`RUL <= 30`), build unit-level splits |
| Feature engineering | `src/features/` | Strictly causal rolling, rate-of-change, EMA, trend, and FFT features; saved preprocessing pipeline |
| Training & tuning | `src/training/` | Train LR, RF, XGBoost, PyTorch LSTM, ensemble; log to MLflow; threshold optimization |
| Inference | `src/inference/` | Load champion pipeline + model, validate cycle window, compute risk level & alert flag |
| Monitoring | `src/monitoring/` | Log predictions & latency, compute PSI/KS drift, track metrics when labels arrive |
| Notebooks | `notebooks/` | Narrative exploration & verification (`01`–`05`) importing exclusively from `src/` |
| REST API | `api/` | FastAPI endpoints with Pydantic schemas, validation, and structured errors |
| Simulator | `simulator/` | Replays held-out test engine cycles into `/predict` to demonstrate real-time alerts |
| Dashboard | `dashboard/` | Streamlit UI showing live sensor trajectories, failure risk, alerts, and model metadata |
| Tests & CI | `tests/`, `.github/` | Automated `pytest` checks run via GitHub Actions |
