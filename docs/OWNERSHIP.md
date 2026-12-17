# Module ownership

Matches the responsibility matrix in the proposal (Section 10).

## Kaynat Ashraf - Lead AI & CV
`pneumoniadx/data/{preprocess,chexpert,chexpert_plus_subset,chexpert_plus,dataset}.py` · `pneumoniadx/models/densenet.py` ·
`pneumoniadx/xai/*` (Grad-CAM) · `pneumoniadx/training/{train_vision,evaluate_vision}.py` ·
`pneumoniadx/evaluation/metrics.py` · `pneumoniadx/common/config.py` · `notebooks/colab_training.ipynb` ·
repo base files (README, requirements, docs) · tests: `test_data_pipeline`, `test_chexpert_plus`, `test_metrics`, `test_vision_models`

## Munaza Kousar - NLP & Multimodal Integration
`pneumoniadx/data/{text_preprocess,symptoms,iu_xray}.py` (iu_xray/symptoms = optional fallbacks) · `pneumoniadx/models/{llm,fusion}.py` ·
`pneumoniadx/training/{train_llm,train_fusion}.py` · `pneumoniadx/evaluation/{text_metrics,ablation}.py` ·
`pneumoniadx/report/{generator,verifier}.py` · tests: `test_text_preprocess`, `test_fusion`, `test_report`

## Shahbaz Ali - Frontend & Reporting
`api/*` (FastAPI) · `app/streamlit_app.py` · `pneumoniadx/report/pdf_report.py` ·
`pneumoniadx/inference/pipeline.py` · `tools/start_demo.ps1` · tests: `test_api_pdf`

## Interfaces between modules
| Producer | Consumer | Contract |
|---|---|---|
| Kaynat `chexpert_plus.py` | everyone | `data/processed/chexpert_splits.csv` (rel_path, patient_id, label, uncertain, history, split …) |
| Kaynat `chexpert_plus.py` | Munaza `train_llm` | `data/processed/chexpert_plus_reports/{train,val,test}.jsonl` (indication, prob, region, pneumonia_label, target) |
| Kaynat `densenet.py` | Munaza fusion, Shahbaz pipeline | `forward_features`, `tokens()` (B,49,1024), `head`, checkpoint with `meta.threshold` |
| Kaynat `gradcam.py` / `overlay.py` | Shahbaz pipeline, Munaza verifier | `compute_gradcam → (cam, prob, sec)`; `describe_region → {side, zone, text}` |
| Munaza `fusion.py`, `llm.py` | Shahbaz pipeline | `CrossAttentionFusion(mode, txt_dim)`, `ClinicalTextEncoder.encode`, `build_prompt` |
| Munaza `generator.py`, `verifier.py` | Shahbaz pipeline | `ReportGenerator.generate(...) → ReportDraft`; `verify_report(...) → VerificationResult` |
| Shahbaz `pipeline.py` | API | `predict(bytes, symptoms, age, sex) → dict` (see `api/schemas.py`) |
