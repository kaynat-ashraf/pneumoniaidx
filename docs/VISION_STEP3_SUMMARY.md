# PneumoniaDx-VL — Step 3 Vision Evaluation Summary

**Author:** Kaynat Ashraf (Lead AI & CV, FYP-I)
**Branch:** `kaynat/ai-cv`
**Scope:** Vision evaluation and documentation only (docs-only change).

---

## 1. Overview

This document records the Step 3 evaluation of the vision (image-only) model for PneumoniaDx-VL.
All numbers below are taken from `outputs/vision_test_metrics.json` and are reported exactly as locked.

- **Evaluation file:** `outputs/vision_test_metrics.json`
- **Evaluation set:** `n = 496` (`n_pos = 202`, `n_neg = 294`)
- **Decision threshold:** `0.431644` (locked from the metrics file)
- **Dataset context:** see the existing `docs/DATASET_CHANGE_NOTE.md` (CheXpert Plus, ~5,300 frontal images, 80/10/10 split). This summary does not restate or modify it.

---

## 2. Locked Metrics

| Metric | Value |
| --- | --- |
| Sample size (`n`) | 496 |
| Positives (`n_pos`) | 202 |
| Negatives (`n_neg`) | 294 |
| Decision threshold | 0.431644 |
| AUC-ROC | 0.775207 |
| AUC-ROC 95% CI | [0.734392, 0.816810] |
| Accuracy | 0.719758 |
| Precision | 0.655172 |
| Recall / Sensitivity | 0.658416 |
| Specificity | 0.761905 |
| F1-score | 0.656790 |

**Confusion matrix** (threshold 0.431644):

|  | Predicted Pneumonia | Predicted Normal |
| --- | --- | --- |
| **Actual Pneumonia** | TP = 133 | FN = 69 |
| **Actual Normal** | FP = 70 | TN = 224 |

---

## 3. Verified Artifacts & Auth

| Item | Status / Detail |
| --- | --- |
| `vision_history.json` | Present, `len = 7` |
| `vision_test_probs.npy` | Present, `shape = (2, 496)`, `dtype = float32` |
| LLM authentication | `HF_TOKEN` (`colab_llama_v3`, READ) verified for `meta-llama/Llama-3.2-1B-Instruct` |

---

## 4. Current Blocker & FYP-II Next Steps

**Blocker:** `data/processed/chexpert_splits.csv` is missing/pending. Because the split file is not available, the evaluation above is not yet split-locked.

**Deferred to FYP-II:**

1. Split-locked re-evaluation once `data/processed/chexpert_splits.csv` is available.
2. Verification of the `(2, 496)` row layout of `vision_test_probs.npy` against the split file.
3. Stratified bootstrap confidence interval for the final metrics.

---

## 5. Ownership Notes

- **Kaynat Ashraf (Lead AI & CV):** vision evaluation and this documentation.
- **Munazza Kousar:** fusion modules (`train_fusion.py`, `clinical_text_fusion.py`) — not modified here.
- **Shahbaz Ali:** API / UI / PDF files — not modified here.
- This change is docs-only: it adds/updates `docs/VISION_STEP3_SUMMARY.md` and nothing else.
