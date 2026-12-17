# Starts the FastAPI backend and the Streamlit portal (two windows).
# Usage (from the repo root):  powershell -ExecutionPolicy Bypass -File tools\start_demo.ps1
$root = Split-Path -Parent $PSScriptRoot
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root'; uvicorn api.main:app --port 8000"
Start-Sleep -Seconds 4
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root'; streamlit run app/streamlit_app.py"
