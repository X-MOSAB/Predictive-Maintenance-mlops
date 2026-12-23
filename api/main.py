"""FastAPI inference service for AI-Powered Predictive Maintenance (Project 8)."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)
from src.inference import PredictiveMaintenanceService
from src.monitoring import PredictionLogger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(PROJECT_ROOT / "models")))
MONITORING_LOG_PATH = Path(
    os.getenv("MONITORING_LOG_PATH", str(PROJECT_ROOT / "monitoring_logs" / "predictions.jsonl"))
)

service = PredictiveMaintenanceService(model_dir=MODEL_DIR)
pred_logger = PredictionLogger(log_path=MONITORING_LOG_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        service.load()
    except FileNotFoundError:
        # Keep /health alive so readiness checks can report model_loaded=False clearly
        pass
    yield


app = FastAPI(
    title="Predictive Maintenance API — Turbofan Failure Risk",
    description=(
        "FastAPI service for NASA C-MAPSS FD001 predictive maintenance. "
        "Accepts a causal window of recent engine cycles and returns failure probability, "
        "risk level (LOW/MEDIUM/HIGH), and alert flag using the exact training preprocessing pipeline."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if service.loaded else "degraded",
        model_loaded=service.loaded,
        model_name=service.metadata.get("model_name") if service.loaded else None,
        model_version=service.metadata.get("model_version") if service.loaded else None,
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["system"])
def model_info() -> ModelInfoResponse:
    if not service.loaded:
        raise HTTPException(status_code=503, detail="Champion model is not loaded.")
    return ModelInfoResponse(**service.model_info())


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(req: PredictRequest) -> PredictResponse:
    if not service.loaded:
        raise HTTPException(status_code=503, detail="Champion model is not loaded.")
    t0 = time.perf_counter()
    try:
        records = [c.model_dump() for c in req.cycles]
        result = service.predict_window(unit_id=req.unit_id, cycles_records=records)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    latest_raw = records[-1]
    latest_sensors = {
        s: float(latest_raw[s]) for s in service.active_sensors if latest_raw.get(s) is not None
    }
    pred_logger.log(
        unit_id=result["unit_id"],
        cycle=result["cycle"],
        failure_probability=result["failure_probability"],
        predicted_label=result["predicted_label"],
        risk_level=result["risk_level"],
        latency_ms=latency_ms,
        model_version=result["model_version"],
        latest_sensors=latest_sensors,
    )
    return PredictResponse(**result, latency_ms=latency_ms)


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
    if not service.loaded:
        raise HTTPException(status_code=503, detail="Champion model is not loaded.")
    t0 = time.perf_counter()
    outputs: list[PredictResponse] = []
    for item in req.items:
        outputs.append(predict(item))
    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return BatchPredictResponse(
        predictions=outputs,
        count=len(outputs),
        total_latency_ms=total_ms,
    )
