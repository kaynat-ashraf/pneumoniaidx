# Note to supervisor: dataset change (MIMIC-CXR → CheXpert Plus)

**To:** Mr. Tariq Mahmood  **From:** Kaynat Ashraf, Munaza Kousar, Shahbaz Ali
**Project:** PneumoniaDx-VL

**Request:** approval to replace MIMIC-CXR with **CheXpert Plus** (Stanford AIMI) as the single data source.

**Reason:** MIMIC-CXR is released only to credentialed users (PhysioNet account, CITI training, signed data-use
agreement) and access could not be obtained in time. Our team already has approved access to CheXpert Plus, which
contains what the proposal needed from MIMIC-CXR: chest X-rays **with their radiology reports** (sectioned into
clinical history, findings and impression) and CheXbert-derived labels including **Pneumonia**.

**Proposed change**

| | Proposal | Updated |
|---|---|---|
| Image classification | CheXpert + MIMIC-CXR | CheXpert Plus frontal images, official CheXbert Pneumonia label, patient-wise 80/10/10 split |
| Report / history text | MIMIC-CXR reports | CheXpert Plus report sections (clinical history = text input; findings + impression = Llama-3 targets) |
| Symptoms paired with images | real notes | real clinical-history section of the report (no synthetic notes needed) |

**Data handling:** because of compute limits we use an enriched **subset** (~5,300 frontal images resized to 256 px,
streamed in Google Colab; nothing stored on laptops or GitHub), in line with the dataset's data-use agreement.

**Unchanged:** DenseNet121, Grad-CAM, Llama-3 + PEFT/LoRA, cross-attention fusion, 80/10/10 split, all mandatory
metrics, FastAPI + Streamlit + ReportLab, radiologist review stage, Pneumonia-only scope.

**Known limitations we will state in the thesis**
* Labels are produced automatically by CheXbert from the report text (not radiologist-annotated); ~9 % of Pneumonia
  labels are "uncertain". We compare U-Zeros / U-Ones / drop and evaluate on certain labels only.
* Positives are over-sampled (natural prevalence ≈ 2 %), so precision/PPV is reported together with the subset
  prevalence; AUC and recall are not affected by this.
* The clinical-history section comes from the same report as the label and may hint at the diagnosis; we report the
  image-only vs text-fused ablation to show how much the text helps.
* The AUC > 90 % target may not be reachable on this label; we request guidance on whether to keep it or to also
  report results on an external pneumonia dataset.
