# Upload Guide - Munaza Kousar (ITECF23BSS29)

## NLP & Multimodal Integration Module

You will upload your files to the team GitHub repository
from your own GitHub account.

## One-time Setup

1. Kaynat creates the repository and adds the other
   team members as collaborators.

2. Configure your Git identity:

```bash
git config --global user.name "Munaza Kousar"
git config --global user.email "munazaniazi3971@gmail.com"
```

3. Clone the team repository:

```bash
git clone https://github.com/kaynat-ashraf/pneumoniaidx.git
cd pneumoniaidx
```

4. Create your branch:

```bash
git checkout -b Munaza
```

If the branch already exists locally, use:

```bash
git checkout Munaza
```

## Add Your Files

Copy your module files into the cloned repository,
keeping the original folder structure.

### Step 1 - Clinical Text Preprocessing

```bash
git add pneumoniadx/data/text_preprocess.py tests/test_text_preprocess.py

git commit -m "Add clinical text preprocessing: de-identification, sections, negation, concept mapping"
```

### Step 2 - Dataset Preparation

```bash
git add pneumoniadx/data/iu_xray.py pneumoniadx/data/symptoms.py

git commit -m "Add optional IU X-Ray report preparation and synthetic symptom generator"
```

### Step 3 - LLM Integration

```bash
git add pneumoniadx/models/llm.py pneumoniadx/training/train_llm.py pneumoniadx/evaluation/text_metrics.py

git commit -m "Add Llama-3 PEFT/LoRA module and LoRA report fine-tuning script"
```

### Step 4 - Multimodal Fusion

```bash
git add pneumoniadx/models/fusion.py pneumoniadx/training/train_fusion.py pneumoniadx/evaluation/ablation.py tests/test_fusion.py

git commit -m "Add cross-attention multimodal fusion, training and ablation"
```

### Step 5 - Report Generation and Verification

```bash
git add pneumoniadx/report/__init__.py pneumoniadx/report/generator.py pneumoniadx/report/verifier.py tests/test_report.py

git commit -m "Add report generator and consistency/unsupported-finding verifier"
```

## Push to GitHub

```bash
git push -u origin Munaza
```

## Create a Pull Request

- Base branch: main
- Compare branch: Munaza
- Title: NLP and Multimodal Integration - Munaza Kousar

Create the pull request and merge it after reviewing
all changes.

## Before the Defense

- Install project dependencies:

```bash
pip install -r requirements.txt
```

- Run all tests:

```bash
pytest -q
```

- Understand the data flow, NLP preprocessing,
  LLM integration, multimodal fusion, report generation
  and verification.

- Follow the university's AI-assisted code policy.