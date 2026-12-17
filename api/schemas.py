"""Pydantic schemas for the FastAPI REST service."""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class PredictResponse(BaseModel):
    demo: bool
    mode: str
    probability: float
    threshold: float
    prediction: str
    confidence: str
    region: dict[str, Any]
    region_text: Optional[str] = None
    findings: str
    impression: str
    report_source: str
    verification: dict[str, Any]
    original_png_b64: str
    heatmap_png_b64: str
    timings: dict[str, float]
    symptoms: str = ""
    age: Optional[int] = None
    sex: Optional[str] = None
    disclaimer: str


class PdfRequest(BaseModel):
    result: PredictResponse
    findings: str = Field(..., max_length=6000, description="Findings text approved/edited by the reviewer")
    impression: str = Field("", max_length=3000)
    decision: str = Field("pending", pattern="^(accepted|edited|rejected|pending)$")
    reviewer_name: str = Field("", max_length=120)
    patient_ref: str = Field("", max_length=80)


class HealthResponse(BaseModel):
    status: str
    mode: str
    device: str
