"""FastAPI REST backend: inference, Grad-CAM, report drafting, verification, PDF.

    uvicorn api.main:app --host 0.0.0.0 --port 8000

Endpoints
    GET  /health       service status + operating mode (multimodal | vision_only | demo)
    POST /predict      multipart: file (+ symptoms, age, sex) -> prediction/heatmap/report/verification
    POST /report/pdf   JSON (prediction + reviewer edits + decision) -> application/pdf
"""
from __future__ import annotations

import logging
import re
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from api.schemas import HealthResponse, PdfRequest, PredictResponse
from pneumoniadx.common import config as C
from pneumoniadx.inference.pipeline import PneumoniaDxPipeline
from pneumoniadx.report.pdf_report import build_pdf

log = logging.getLogger("pneumoniadx.api")
ALLOWED_SEX = {"male", "female", "other"}


def create_app(pipeline: PneumoniaDxPipeline | None = None) -> FastAPI:
    pipe = pipeline or PneumoniaDxPipeline()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pipe.load()                       # load weights once at startup
        yield

    app = FastAPI(title="PneumoniaDx-VL API", version="1.0.0", lifespan=lifespan,
                  description="Multimodal chest X-ray pneumonia assistant. " + C.DISCLAIMER)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    app.state.pipeline = pipe

    @app.get("/health", response_model=HealthResponse)
    def health():
        p = app.state.pipeline.load()
        return HealthResponse(status="ok", mode=p.mode, device=p.device)

    @app.post("/predict", response_model=PredictResponse)
    async def predict(file: UploadFile = File(...), symptoms: str = Form(""),
                      age: Optional[int] = Form(None), sex: Optional[str] = Form(None)):
        name = (file.filename or "").lower()
        ext = "." + name.rsplit(".", 1)[-1] if "." in name else ""
        data = await file.read()
        if not data:
            raise HTTPException(400, "Empty file.")
        if len(data) > C.MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"File larger than {C.MAX_UPLOAD_MB} MB.")
        if ext not in C.ALLOWED_IMAGE_EXT and data[128:132] != b"DICM":
            raise HTTPException(415, f"Unsupported file type '{ext}'. Use PNG, JPEG or DICOM.")
        if len(symptoms) > 2000:
            raise HTTPException(422, "Symptoms text too long (max 2000 characters).")
        if age is not None and not (0 <= age <= 120):
            raise HTTPException(422, "Age must be between 0 and 120.")
        sex = sex.lower().strip() if sex else None
        if sex and sex not in ALLOWED_SEX:
            raise HTTPException(422, f"sex must be one of {sorted(ALLOWED_SEX)}.")
        symptoms = re.sub(r"[\x00-\x08\x0b-\x1f]", " ", symptoms).strip()
        try:
            return app.state.pipeline.predict(data, symptoms, age, sex)
        except ValueError as e:                       # undecodable image
            raise HTTPException(400, str(e))
        except Exception as e:
            log.exception("Inference failed")
            raise HTTPException(500, f"Inference failed: {type(e).__name__}")

    @app.post("/report/pdf")
    def report_pdf(req: PdfRequest):
        try:
            pdf = build_pdf(req.result.model_dump(), req.findings, req.impression,
                            req.decision, req.reviewer_name, req.patient_ref)
        except Exception as e:
            log.exception("PDF generation failed")
            raise HTTPException(500, f"PDF generation failed: {type(e).__name__}")
        return Response(pdf, media_type="application/pdf",
                        headers={"Content-Disposition": 'attachment; filename="pneumoniadx_report.pdf"'})

    return app


app = create_app()
