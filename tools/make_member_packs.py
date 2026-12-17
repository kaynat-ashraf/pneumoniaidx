"""Build one upload folder (+ zip) per team member from the single repository.

    python tools/make_member_packs.py            # writes ../pneumoniadx_upload/<member>/ and .zip

Every pack keeps the repository-relative paths, so when all three members copy their
pack into the same git clone the result is the complete project.
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "pneumoniadx_upload"

OWNERS: dict[str, dict] = {
    "kaynat": {
        "title": "Kaynat Ashraf (ITECF23BSS34) - Lead AI & CV module (+ repo base files)",
        "branch": "kaynat/ai-cv",
        "commits": [
            ("Project scaffold: README, requirements, config, gitignore, docs", [
                "README.md", "requirements.txt", "requirements-train.txt", ".gitignore",
                "checkpoints/.gitkeep", "outputs/.gitkeep", "docs/", "pneumoniadx/__init__.py",
                "pneumoniadx/common/", "tools/make_member_packs.py"]),
            ("Add image preprocessing, CheXpert-small preparation and dataset loader", [
                "pneumoniadx/data/__init__.py", "pneumoniadx/data/preprocess.py",
                "pneumoniadx/data/chexpert.py", "pneumoniadx/data/dataset.py", "tests/__init__.py",
                "tests/conftest.py", "tests/test_data_pipeline.py"]),
            ("Add CheXpert Plus (Redivis) subset builder, patient-wise splits and report records", [
                "pneumoniadx/data/chexpert_plus_subset.py", "pneumoniadx/data/chexpert_plus.py",
                "tests/test_chexpert_plus.py"]),
            ("Add DenseNet121 model, training and evaluation scripts", [
                "pneumoniadx/models/__init__.py", "pneumoniadx/models/densenet.py",
                "pneumoniadx/training/__init__.py", "pneumoniadx/training/train_vision.py",
                "pneumoniadx/training/evaluate_vision.py", "pneumoniadx/evaluation/__init__.py",
                "pneumoniadx/evaluation/metrics.py", "tests/test_metrics.py", "tests/test_vision_models.py"]),
            ("Add Grad-CAM explainability and Colab training notebook", [
                "pneumoniadx/xai/", "notebooks/colab_training.ipynb"]),
        ],
    },
    "munaza": {
        "title": "Munaza Kousar (ITECF23BSS29) - NLP & Multimodal Integration module",
        "branch": "munaza/nlp-fusion",
        "commits": [
            ("Add clinical text preprocessing: de-identification, sections, negation, concept mapping", [
                "pneumoniadx/data/text_preprocess.py", "tests/test_text_preprocess.py"]),
            ("Add optional IU X-Ray report preparation and synthetic symptom generator", [
                "pneumoniadx/data/iu_xray.py", "pneumoniadx/data/symptoms.py"]),
            ("Add Llama-3 PEFT/LoRA module and LoRA report fine-tuning script", [
                "pneumoniadx/models/llm.py", "pneumoniadx/training/train_llm.py",
                "pneumoniadx/evaluation/text_metrics.py"]),
            ("Add cross-attention multimodal fusion, training and ablation", [
                "pneumoniadx/models/fusion.py", "pneumoniadx/training/train_fusion.py",
                "pneumoniadx/evaluation/ablation.py", "tests/test_fusion.py"]),
            ("Add report generator and consistency/unsupported-finding verifier", [
                "pneumoniadx/report/__init__.py", "pneumoniadx/report/generator.py",
                "pneumoniadx/report/verifier.py", "tests/test_report.py"]),
        ],
    },
    "shahbaz": {
        "title": "Shahbaz Ali (ITECF23BSS33) - Frontend & Reporting module",
        "branch": "shahbaz/api-ui",
        "commits": [
            ("Add inference pipeline integrating vision, fusion, report and verification", [
                "pneumoniadx/inference/"]),
            ("Add FastAPI backend: /health, /predict, /report/pdf with validation", [
                "api/", "tests/test_api_pdf.py"]),
            ("Add ReportLab PDF report generator", ["pneumoniadx/report/pdf_report.py"]),
            ("Add Streamlit doctor/radiologist portal and demo launcher", [
                "app/", "tools/start_demo.ps1"]),
        ],
    },
}

GUIDE = """# Upload guide - {title}

You will upload your files to the team GitHub repository **from your own account**.

## One-time setup
1. Kaynat creates an empty repository (e.g. `pneumoniadx`) and adds the other two as collaborators
   (Settings -> Collaborators). Kaynat pushes first (it contains the base files); the others pull after that.
2. Install Git, then set YOUR identity (use your own name and your GitHub email):
   ```
   git config --global user.name  "<your name>"
   git config --global user.email "<your GitHub email>"
   ```
3. Clone the repo:
   ```
   git clone https://github.com/<owner>/pneumoniadx.git
   cd pneumoniadx
   git checkout -b {branch}
   ```

## Add your files
Copy the contents of this folder (everything except this guide) into the cloned repository,
keeping the same folder structure. Then commit in the steps below (one commit per step):

{commits}

## Push and open a Pull Request
```
git push -u origin {branch}
```
Open a Pull Request on GitHub ({branch} -> main) and merge it (Kaynat's goes first).

## Before the defense
* Run the tests: `pip install -r requirements.txt` then `pytest -q`.
* Read your files and be able to explain every one of them (data flow, why each design choice was made).
* Check your university's policy on AI-assisted code and disclose it if required.
"""


def expand(entries: list[str]) -> list[Path]:
    files: list[Path] = []
    for e in entries:
        p = ROOT / e
        if p.is_dir():
            files += [f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts
                      and f.suffix != ".pyc"]
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"{e} listed in OWNERS but not found")
    return files


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    seen: dict[Path, str] = {}
    for member, info in OWNERS.items():
        dest = OUT / member
        lines = []
        for i, (msg, entries) in enumerate(info["commits"], 1):
            lines.append(f"**Step {i}**\n```\ngit add " + " ".join(entries) + f'\ngit commit -m "{msg}"\n```\n')
            for f in expand(entries):
                rel = f.relative_to(ROOT)
                if rel in seen:
                    raise SystemExit(f"{rel} assigned to both {seen[rel]} and {member}")
                seen[rel] = member
                (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest / rel)
        (dest / "UPLOAD_GUIDE.md").write_text(
            GUIDE.format(title=info["title"], branch=info["branch"], commits="\n".join(lines)), encoding="utf-8")
        shutil.make_archive(str(OUT / member), "zip", dest)
        print(f"{member}: {sum(1 for v in seen.values() if v == member)} files")

    # every tracked project file must belong to someone
    all_files = {f.relative_to(ROOT) for f in ROOT.rglob("*") if f.is_file()
                 and "__pycache__" not in f.parts and ".pytest_cache" not in f.parts
                 and f.suffix != ".pyc" and ".git" not in f.parts}
    missing = sorted(str(p) for p in all_files - set(seen))
    if missing:
        print("WARNING - files not assigned to anyone:", *missing, sep="\n  ")
    print("packs written to", OUT)


if __name__ == "__main__":
    main()
