"""Central configuration for PneumoniaDx-VL.

All paths can be overridden with environment variables so the same code runs on
a laptop, on Google Colab (Drive paths) and in the FastAPI service.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("PNEUMONIADX_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = Path(os.environ.get("PNEUMONIADX_DATA", ROOT / "data"))
CHECKPOINT_DIR = Path(os.environ.get("PNEUMONIADX_CKPT", ROOT / "checkpoints"))
OUTPUT_DIR = Path(os.environ.get("PNEUMONIADX_OUT", ROOT / "outputs"))

# --- datasets -------------------------------------------------------------
# PRIMARY: CheXpert Plus subset (Stanford AIMI, via Redivis) built by
#   python -m pneumoniadx.data.chexpert_plus_subset   -> images/ + manifest.csv
CHEXPLUS_DIR = Path(os.environ.get("PNEUMONIADX_CHEXPLUS", DATA_DIR / "chexpert_plus_subset"))
CHEXPLUS_MANIFEST = CHEXPLUS_DIR / "manifest.csv"
CHEXPLUS_REPORTS_DIR = DATA_DIR / "processed" / "chexpert_plus_reports"  # train/val/test .jsonl
# CheXpert-small (Kaggle "ashery/chexpert"): folder that contains train.csv,
# valid.csv and the "CheXpert-v1.0-small" image folders.
CHEXPERT_DIR = DATA_DIR / "chexpert"
# IU X-Ray / Open-I (Kaggle "raddar/chest-xrays-indiana-university"):
# indiana_reports.csv, indiana_projections.csv and images/
IU_XRAY_DIR = DATA_DIR / "iu_xray"
PROCESSED_DIR = DATA_DIR / "processed"
# Folder the split CSV's ``rel_path`` is relative to (override with PNEUMONIADX_IMAGE_ROOT).
# Defaults to the CheXpert Plus subset when it exists, else classic CheXpert-small.
IMAGE_ROOT = Path(os.environ.get(
    "PNEUMONIADX_IMAGE_ROOT", CHEXPLUS_DIR if CHEXPLUS_MANIFEST.exists() else CHEXPERT_DIR))
CHEXPERT_SPLITS_CSV = PROCESSED_DIR / "chexpert_splits.csv"
IU_SPLITS_DIR = PROCESSED_DIR / "iu_xray"  # train/val/test .jsonl (optional, legacy)

# --- image ----------------------------------------------------------------
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# --- experiment -----------------------------------------------------------
SEED = 42
SPLIT_RATIOS = (0.8, 0.1, 0.1)  # train / val / test (proposal, Section 8)
DEFAULT_THRESHOLD = 0.5

# --- checkpoints ----------------------------------------------------------
VISION_CKPT = CHECKPOINT_DIR / "densenet121_pneumonia.pt"
FUSION_CKPT = CHECKPOINT_DIR / "fusion_cross_attention.pt"
LLM_ADAPTER_DIR = CHECKPOINT_DIR / "llm_lora"

# Llama-3 family model (gated on HuggingFace: accept Meta's licence first).
# 1B/3B fit a free Colab T4; use Meta-Llama-3-8B-Instruct on a bigger GPU.
LLM_BASE_MODEL = os.environ.get("LLM_BASE_MODEL", "meta-llama/Llama-3.2-1B-Instruct")

# --- service --------------------------------------------------------------
API_URL = os.environ.get("PNEUMONIADX_API_URL", "http://127.0.0.1:8000")
MAX_UPLOAD_MB = 15
ALLOWED_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".dcm", ".dicom"}

DISCLAIMER = (
    "AI-generated draft for educational/research use. It is NOT a medical device "
    "and NOT a diagnosis. A qualified doctor/radiologist must review, edit and "
    "approve every finding before any clinical use."
)


def ensure_dirs() -> None:
    for p in (PROCESSED_DIR, CHECKPOINT_DIR, OUTPUT_DIR):
        p.mkdir(parents=True, exist_ok=True)
