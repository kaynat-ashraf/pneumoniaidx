# PneumoniaDx-VL

**A multimodal vision-language system for chest X-ray Pneumonia diagnosis and automated clinical report drafting**
Capstone (FYP) · Department of CS & IT, Thal University, Bhakkar · Supervisor: Mr. Tariq Mahmood

| Member | Roll no. | Module |
|---|---|---|
| Kaynat Ashraf | ITECF23BSS34 | AI & CV: data, DenseNet121, Grad-CAM, evaluation |
| Munaza Kousar | ITECF23BSS29 | NLP & multimodal: Llama-3 LoRA, cross-attention fusion, report + verification |
| Shahbaz Ali | ITECF23BSS33 | Frontend & reporting: FastAPI, Streamlit, PDF, testing |

> **Not a medical device.** Output is an AI *draft* that a doctor/radiologist must review.

## Pipeline

```
Streamlit portal ──HTTP──▶ FastAPI ──▶ preprocessing (CLAHE, denoise, resize / text cleaning)
                                          ├─ DenseNet121 ──▶ 49 image tokens ─┐
                                          │        └─▶ Grad-CAM heatmap + region
                                          └─ Llama-3 (+LoRA) ─▶ text tokens ──┴▶ cross-attention fusion ▶ P(pneumonia)
                          report draft (Llama-3 LoRA | template) ▶ verification ▶ radiologist review ▶ PDF
```

## Datasets (MIMIC-CXR is **not** used)

| Dataset | Used for |
|---|---|
| **CheXpert Plus** (Stanford AIMI, via Redivis) | Chest X-rays **and** their radiology reports. Official CheXbert Pneumonia label (1 / 0 / uncertain) → DenseNet121 + Grad-CAM + fusion; real report sections (clinical history → text input, findings/impression → Llama-3 LoRA targets) |

Only a small **enriched subset** (~5,300 frontal images, resized to 256 px, ~1 GB) is streamed from Redivis in Colab
(`pneumoniadx/data/chexpert_plus_subset.py`); nothing is downloaded to a laptop. Positives are over-sampled
(natural prevalence is ~2 %), so precision/PPV on the test split is **higher than in a real population**; AUC/recall
are comparable. The split is **patient-wise** 80/10/10. Uncertain labels are trained with the chosen policy
(`--uncertain zeros|ones|drop`) and **excluded from val/test** metrics.
Dataset change vs. the proposal: see [docs/DATASET_CHANGE_NOTE.md](docs/DATASET_CHANGE_NOTE.md).
The text input is the **real clinical-history section** of the report (`--text-source real`, default).
The synthetic symptom generator (`data/symptoms.py`) and the IU X-Ray loader (`data/iu_xray.py`) are kept only as optional fallbacks.
**Data-use agreement:** never put images, `manifest.csv` or reports on GitHub.

## Setup

```bash
pip install -r requirements.txt            # API, UI, PDF, tests (works on any laptop)
pip install -r requirements-train.txt      # torch, transformers, peft... (Colab GPU)
pytest -q                                  # run the test-suite
```

### Run the full web app (works immediately, in clearly-labelled DEMO mode until models are trained)
```bash
uvicorn api.main:app --port 8000
streamlit run app/streamlit_app.py
```
Mode is shown in the UI: `demo` (placeholder output) → `vision_only` (after step 3) → `multimodal` (after step 6).

## Training workflow (Colab, see `notebooks/colab_training.ipynb`)

```bash
# 0. data (Colab, needs Redivis access): build the subset, then the training tables
python -m pneumoniadx.data.chexpert_plus_subset --ref-df ... --ref-labels ... --ref-png ... --test   # 60-image test run first
python -m pneumoniadx.data.chexpert_plus_subset --ref-df ... --ref-labels ... --ref-png ...          # full subset (resumable)
python -m pneumoniadx.data.chexpert_plus --uncertain zeros    # split CSV + report records (patient-wise 80/10/10)
# 1. Kaynat
python -m pneumoniadx.training.train_vision --epochs 12      # DenseNet121 -> checkpoints/densenet121_pneumonia.pt
python -m pneumoniadx.training.evaluate_vision               # metrics, ROC, Grad-CAM samples, timing (<2 s)
# 2. Munaza
python -m pneumoniadx.training.train_llm                     # Llama-3 + LoRA (QLoRA 4-bit) on real reports
python -m pneumoniadx.training.train_fusion --mode image_only
python -m pneumoniadx.training.train_fusion --mode concat
python -m pneumoniadx.training.train_fusion --mode cross_attention   # text = real clinical history
python -m pneumoniadx.evaluation.ablation                    # ablation table
```
Copy `checkpoints/` back to the machine running the API (they are git-ignored).

Llama-3 is gated: accept Meta's licence on HuggingFace and `huggingface-cli login`.
Default model is `meta-llama/Llama-3.2-1B-Instruct` (fits a free T4); set `LLM_BASE_MODEL` for 3B/8B.

## Evaluation (proposal §8)
AUC-ROC, Accuracy, Precision, Recall, F1, Sensitivity, Specificity + confusion matrix on the **held-out test split**
(threshold chosen on validation only). Ablations: backbone, uncertain-label policy, image-only vs concat vs
cross-attention. Report quality: ROUGE-L, claim/evidence agreement, verifier flags. Clinical review: doctor/radiologist form.

## Repository layout

```
pneumoniadx/ common/ data/ models/ xai/ training/ evaluation/ report/ inference/   # Python package
api/  (FastAPI)   app/  (Streamlit)   tests/   notebooks/   docs/   tools/
```
Ownership of every file is listed in [docs/OWNERSHIP.md](docs/OWNERSHIP.md).

## Honest notes
* CheXpert Plus Pneumonia labels are produced automatically by CheXbert from the report (not by radiologists), are
  rare (~2 %) and ~9 % uncertain; reaching AUC > 90 % is not guaranteed. Report what you measure, with the bootstrap CI,
  and discuss the gap to the proposal target. State the enriched-subset prevalence next to every precision value.
* The clinical-history text comes from the same report as the label, so a history such as "r/o pneumonia" can leak
  signal; compare `image_only` vs `concat` vs `cross_attention` and discuss this in the thesis.
* Grad-CAM explains the **visual branch**; the fused probability can differ slightly from the visual probability.
* The verifier is rule-based (lexicon + negation rules), so it catches contradictions and unsupported claims,
  not every possible error.
