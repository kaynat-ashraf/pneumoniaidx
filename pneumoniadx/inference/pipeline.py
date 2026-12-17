"""End-to-end inference used by the FastAPI service.

Operating modes (reported to the UI/PDF so nothing is silently faked):
  * ``multimodal``  - DenseNet121 + Llama-3 + cross-attention fusion (+ LLM report if adapter exists)
  * ``vision_only`` - DenseNet121 checkpoint only; template report
  * ``demo``        - no trained weights / no torch: deterministic PLACEHOLDER output so the
                      UI, API, PDF and tests can be developed and demonstrated. NOT a prediction.
"""
from __future__ import annotations

import base64
import hashlib
import logging
import os
import threading
import time

import cv2
import numpy as np

from pneumoniadx.common import config as C
from pneumoniadx.data.preprocess import preprocess
from pneumoniadx.report.generator import ReportGenerator, confidence_word
from pneumoniadx.report.verifier import verify_report
from pneumoniadx.xai.overlay import describe_region, overlay_heatmap

log = logging.getLogger("pneumoniadx.pipeline")


def _png_b64(rgb_or_gray: np.ndarray) -> str:
    arr = rgb_or_gray
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", arr)
    return base64.b64encode(buf.tobytes()).decode()


def compose_clinical_text(symptoms: str, age=None, sex=None) -> str:
    sym = (symptoms or "").strip() or "No clinical history provided."
    who = ""
    if age is not None and sex in ("male", "female"):
        who = f"{int(age)}-year-old {sex}. "
    elif age is not None:
        who = f"{int(age)}-year-old patient. "
    return who + sym


class PneumoniaDxPipeline:
    def __init__(self, force_demo: bool | None = None):
        if force_demo is None:
            force_demo = os.environ.get("PNEUMONIADX_DEMO", "0") == "1"
        self.force_demo = force_demo
        self.mode = "demo"
        self.vision = self.fusion = self.text_enc = None
        self.vision_thr = self.fusion_thr = C.DEFAULT_THRESHOLD
        self.generator = ReportGenerator()
        self.device = "cpu"
        self._lock = threading.Lock()
        self._loaded = False

    # ------------------------------------------------------------------ loading
    def load(self) -> "PneumoniaDxPipeline":
        if self._loaded:
            return self
        self._loaded = True
        if self.force_demo:
            log.warning("DEMO mode forced."); return self
        try:
            import torch
            from pneumoniadx.models.densenet import load_vision_checkpoint
        except ImportError:
            log.warning("torch not installed -> DEMO mode."); return self
        if not C.VISION_CKPT.exists():
            log.warning("No vision checkpoint at %s -> DEMO mode.", C.VISION_CKPT); return self

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.vision, meta = load_vision_checkpoint(C.VISION_CKPT, self.device)
        self.vision_thr = meta.get("threshold", C.DEFAULT_THRESHOLD)
        self.mode = "vision_only"

        if C.FUSION_CKPT.exists():
            try:
                from pneumoniadx.models.fusion import CrossAttentionFusion
                from pneumoniadx.models.llm import ClinicalTextEncoder, load_llm
                ck = torch.load(C.FUSION_CKPT, map_location=self.device)
                llm, tok = load_llm(ck["meta"].get("llm_base", C.LLM_BASE_MODEL),
                                    adapter=C.LLM_ADAPTER_DIR, four_bit="auto")
                self.text_enc = ClinicalTextEncoder(llm, tok)
                self.fusion = CrossAttentionFusion(ck["meta"]["mode"], txt_dim=ck["meta"]["txt_dim"]).to(self.device)
                self.fusion.load_state_dict(ck["state_dict"]); self.fusion.eval()
                self.fusion_thr = ck["meta"].get("threshold", C.DEFAULT_THRESHOLD)
                self.mode = "multimodal"
                if C.LLM_ADAPTER_DIR.exists():
                    self.generator = ReportGenerator(llm, tok)
            except Exception as e:                    # keep serving with the vision model
                log.exception("Fusion/LLM unavailable, falling back to vision_only: %s", e)
        log.info("Pipeline ready in mode=%s on %s", self.mode, self.device)
        return self

    # ------------------------------------------------------------------ demo
    @staticmethod
    def _demo_outputs(data: bytes, gray: np.ndarray):
        h = int.from_bytes(hashlib.sha256(data).digest()[:8], "big")
        prob = 0.05 + (h % 9000) / 10000.0
        cx, cy = 0.25 + ((h >> 8) % 50) / 100, 0.3 + ((h >> 16) % 45) / 100
        yy, xx = np.mgrid[0:gray.shape[0], 0:gray.shape[1]]
        s = 0.12 * gray.shape[0]
        cam = np.exp(-(((xx / gray.shape[1] - cx) ** 2 + (yy / gray.shape[0] - cy) ** 2)
                       / (2 * (s / gray.shape[0]) ** 2))).astype(np.float32)
        return float(prob), cam

    # ------------------------------------------------------------------ predict
    def predict(self, image_bytes: bytes, symptoms: str = "", age: int | None = None,
                sex: str | None = None) -> dict:
        self.load()
        t_all = time.perf_counter()
        arr, gray = preprocess(image_bytes)           # raises ValueError for bad images
        clinical_text = compose_clinical_text(symptoms, age, sex)

        with self._lock:
            if self.mode == "demo":
                prob, cam = self._demo_outputs(image_bytes, gray)
                thr, t_cam = C.DEFAULT_THRESHOLD, 0.0
            else:
                import torch
                from pneumoniadx.xai.gradcam import compute_gradcam
                x = torch.from_numpy(arr)[None].to(self.device)
                cam, p_vis, t_cam = compute_gradcam(self.vision, x)
                prob, thr = p_vis, self.vision_thr
                if self.mode == "multimodal":
                    with torch.no_grad():
                        txt, mask = self.text_enc.encode([clinical_text])
                        prob = float(torch.sigmoid(self.fusion(self.vision.tokens(x), txt.to(self.device),
                                                               mask.to(self.device)).float())[0])
                    thr = self.fusion_thr

        positive = prob >= thr
        region = describe_region(cam)
        region_text = region["text"] if region["side"] != "unspecified" else None
        draft = self.generator.generate(prob, thr, region_text if positive else None, clinical_text)
        verification = verify_report(draft.text, prob, thr, region, clinical_text)

        return {
            "demo": self.mode == "demo",
            "mode": self.mode,
            "probability": round(prob, 4),
            "threshold": round(float(thr), 4),
            "prediction": "Pneumonia suspected" if positive else "No pneumonia detected",
            "confidence": confidence_word(prob, thr),
            "region": region,
            "region_text": region_text,
            "findings": draft.findings,
            "impression": draft.impression,
            "report_source": draft.source,
            "verification": verification.to_dict(),
            "original_png_b64": _png_b64(gray),
            "heatmap_png_b64": _png_b64(overlay_heatmap(gray, cam)),
            "timings": {"gradcam_s": round(t_cam, 4), "total_s": round(time.perf_counter() - t_all, 4)},
            "symptoms": symptoms or "",
            "age": age, "sex": sex,
            "disclaimer": C.DISCLAIMER,
        }
