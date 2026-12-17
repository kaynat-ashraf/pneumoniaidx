# Upload guide - Shahbaz Ali (ITECF23BSS33) - Frontend & Reporting module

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
   git checkout -b shahbaz/api-ui
   ```

## Add your files
Copy the contents of this folder (everything except this guide) into the cloned repository,
keeping the same folder structure. Then commit in the steps below (one commit per step):

**Step 1**
```
git add pneumoniadx/inference/
git commit -m "Add inference pipeline integrating vision, fusion, report and verification"
```

**Step 2**
```
git add api/ tests/test_api_pdf.py
git commit -m "Add FastAPI backend: /health, /predict, /report/pdf with validation"
```

**Step 3**
```
git add pneumoniadx/report/pdf_report.py
git commit -m "Add ReportLab PDF report generator"
```

**Step 4**
```
git add app/ tools/start_demo.ps1
git commit -m "Add Streamlit doctor/radiologist portal and demo launcher"
```


## Push and open a Pull Request
```
git push -u origin shahbaz/api-ui
```
Open a Pull Request on GitHub (shahbaz/api-ui -> main) and merge it (Kaynat's goes first).

## Before the defense
* Run the tests: `pip install -r requirements.txt` then `pytest -q`.
* Read your files and be able to explain every one of them (data flow, why each design choice was made).
* Check your university's policy on AI-assisted code and disclose it if required.
