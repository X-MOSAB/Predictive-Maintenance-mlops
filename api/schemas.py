"""Pydantic request and response schemas for the predictive maintenance API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class CycleReading(BaseModel):
    cycle: int = Field(..., ge=1, description="Operational cycle index (1-based).")
    op_setting_1: float = 0.0
    op_setting_2: float = 0.0
    op_setting_3: float = 0.0
    s1: float | None = None
    s2: float
    s3: float
    s4: float
    s5: float | None = None
    s6: float
    s7: float
    s8: float
    s9: float
    s10: float | None = None
    s11: float
    s12: float
    s13: float
    s14: float
    s15: float
    s16: float | None = None
    s17: float
    s18: float | None = None
    s19: float | None = None
    s20: float
    s21: float


class PredictRequest(BaseModel):
    unit_id: int = Field(..., ge=1, description="Engine unit identifier.")
    cycles: list[CycleReading] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Chronological window of recent cycles for this engine unit.",
    )


class PredictResponse(BaseModel):
    unit_id: int
    cycle: int
    window_length: int
    failure_probability: float
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    alert_flag: bool
    predicted_label: int
    threshold_used: float
    model_name: str
    model_version: str
    latency_ms: float


class BatchPredictRequest(BaseModel):
    items: list[PredictRequest] = Field(..., min_length=1, max_length=200)


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    count: int
    total_latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None = None
    model_version: str | None = None


class ModelInfoResponse(BaseModel):
    model_name: str | None
    model_version: str | None
    dataset_id: str | None
    data_version: str | None
    failure_horizon_cycles: int | None
    threshold: float | None
    risk_levels: dict[str, Any] | None
    active_sensors: list[str]
    n_features: int
    feature_groups: list[str]
    validation_metrics: dict[str, Any] | None
    test_metrics: dict[str, Any] | None
