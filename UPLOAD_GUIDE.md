# Upload guide - Munaza Kousar (ITECF23BSS29) - NLP & Multimodal Integration module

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
   git checkout -b munaza/nlp-fusion
   ```

## Add your files
Copy the contents of this folder (everything except this guide) into the cloned repository,
keeping the same folder structure. Then commit in the steps below (one commit per step):

**Step 1**
```
git add pneumoniadx/data/text_preprocess.py tests/test_text_preprocess.py
git commit -m "Add clinical text preprocessing: de-identification, sections, negation, concept mapping"
```

**Step 2**
```
git add pneumoniadx/data/iu_xray.py pneumoniadx/data/symptoms.py
git commit -m "Add optional IU X-Ray report preparation and synthetic symptom generator"
```

**Step 3**
```
git add pneumoniadx/models/llm.py pneumoniadx/training/train_llm.py pneumoniadx/evaluation/text_metrics.py
git commit -m "Add Llama-3 PEFT/LoRA module and LoRA report fine-tuning script"
```

**Step 4**
```
git add pneumoniadx/models/fusion.py pneumoniadx/training/train_fusion.py pneumoniadx/evaluation/ablation.py tests/test_fusion.py
git commit -m "Add cross-attention multimodal fusion, training and ablation"
```

**Step 5**
```
git add pneumoniadx/report/__init__.py pneumoniadx/report/generator.py pneumoniadx/report/verifier.py tests/test_report.py
git commit -m "Add report generator and consistency/unsupported-finding verifier"
```


## Push and open a Pull Request
```
git push -u origin munaza/nlp-fusion
```
Open a Pull Request on GitHub (munaza/nlp-fusion -> main) and merge it (Kaynat's goes first).

## Before the defense
* Run the tests: `pip install -r requirements.txt` then `pytest -q`.
* Read your files and be able to explain every one of them (data flow, why each design choice was made).
* Check your university's policy on AI-assisted code and disclose it if required.
