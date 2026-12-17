"""Streamlit doctor/radiologist web portal (talks to the FastAPI backend).

    streamlit run app/streamlit_app.py

Layout follows proposal Section 6: input area | evidence area | prediction area,
then the editable report and the radiologist review/action area.
"""
from __future__ import annotations

import base64
import os

import requests
import streamlit as st

API_URL_DEFAULT = os.environ.get("PNEUMONIADX_API_URL", "http://127.0.0.1:8000")
DISCLAIMER = ("AI-generated draft for educational/research use. It is NOT a medical device and NOT a "
              "diagnosis. A qualified doctor/radiologist must review, edit and approve every finding.")

st.set_page_config(page_title="PneumoniaDx-VL", page_icon="🫁", layout="wide")


def b64_to_bytes(s: str) -> bytes:
    return base64.b64decode(s)


def api_health(url: str):
    try:
        r = requests.get(f"{url}/health", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("PneumoniaDx-VL")
    api_url = st.text_input("API URL", API_URL_DEFAULT)
    health = api_health(api_url)
    if health:
        st.success(f"API online · mode: {health['mode']} · {health['device']}")
    else:
        st.error("API not reachable. Start it with:\n\n`uvicorn api.main:app --port 8000`")
    st.caption("Doctor/radiologist-in-the-loop assistant for Pneumonia on chest X-rays.")
    st.warning(DISCLAIMER)

st.title("🫁 PneumoniaDx-VL — AI-assisted chest X-ray reporting")

if "result" not in st.session_state:
    st.session_state.result = None

col_in, col_ev, col_pred = st.columns([1.0, 1.7, 1.1], gap="large")

# ---------------------------------------------------------------- input area
with col_in:
    st.subheader("1 · Input")
    upload = st.file_uploader("Chest X-ray (PNG, JPEG, DICOM)", type=["png", "jpg", "jpeg", "dcm"])
    patient_ref = st.text_input("Patient reference (no names)", placeholder="e.g. CASE-0042")
    c1, c2 = st.columns(2)
    age = c1.number_input("Age", min_value=0, max_value=120, value=0, help="0 = not provided")
    sex = c2.selectbox("Sex", ["not specified", "male", "female", "other"])
    symptoms = st.text_area("Clinical symptoms / history", height=140, max_chars=2000,
                            placeholder="e.g. fever and productive cough for 4 days, shortness of breath")
    analyze = st.button("Analyze X-ray", type="primary", use_container_width=True,
                        disabled=upload is None or health is None)

    if analyze and upload is not None:
        with st.spinner("Running multimodal analysis…"):
            try:
                files = {"file": (upload.name, upload.getvalue(), upload.type or "application/octet-stream")}
                data = {"symptoms": symptoms}
                if age:
                    data["age"] = int(age)
                if sex != "not specified":
                    data["sex"] = sex
                r = requests.post(f"{api_url}/predict", files=files, data=data, timeout=180)
                if r.status_code == 200:
                    st.session_state.result = r.json()
                    st.session_state.patient_ref = patient_ref
                    st.session_state.pop("pdf_bytes", None)
                else:
                    st.session_state.result = None
                    st.error(f"Server error {r.status_code}: {r.json().get('detail', r.text)}")
            except requests.exceptions.RequestException as e:
                st.session_state.result = None
                st.error(f"Could not reach the API: {e}")

res = st.session_state.result

# ---------------------------------------------------------------- evidence area
with col_ev:
    st.subheader("2 · Evidence")
    if res is None:
        st.info("Upload an X-ray and press **Analyze X-ray**.")
    else:
        if res["demo"]:
            st.error("DEMO MODE — no trained models are loaded. The output below is a PLACEHOLDER, "
                     "not a real prediction.")
        i1, i2 = st.columns(2)
        i1.image(b64_to_bytes(res["original_png_b64"]), caption="Preprocessed X-ray", use_container_width=True)
        i2.image(b64_to_bytes(res["heatmap_png_b64"]), caption="Grad-CAM evidence", use_container_width=True)
        t = res["timings"]
        st.caption(f"Grad-CAM {t['gradcam_s']:.2f}s · total {t['total_s']:.2f}s")

# ---------------------------------------------------------------- prediction area
with col_pred:
    st.subheader("3 · Prediction")
    if res is not None:
        pos = res["probability"] >= res["threshold"]
        st.metric("Pneumonia probability", f"{res['probability']:.1%}")
        st.progress(min(max(res["probability"], 0.0), 1.0))
        (st.error if pos else st.success)(res["prediction"])
        st.write(f"**Confidence:** {res['confidence']}  \n**Threshold:** {res['threshold']:.2f}  \n"
                 f"**Evidence region:** {res['region_text'] or 'not localised'}")
        ver = res["verification"]
        badge = {"consistent": "✅ Consistent", "needs_review": "⚠️ Needs review",
                 "inconsistent": "❌ Inconsistent"}[ver["status"]]
        st.markdown(f"#### Verification: {badge}")
        for c in ver["checks"]:
            if c["severity"] == "info" and c["passed"]:
                continue
            st.markdown(f"{'✔️' if c['passed'] else '🔸'} **{c['name'].replace('_', ' ')}** — {c['detail']}")

# ---------------------------------------------------------------- report + review
if res is not None:
    st.divider()
    st.subheader("4 · AI report draft (editable) and radiologist review")
    st.caption(f"Draft source: {res['report_source']} · edit freely before accepting.")
    findings = st.text_area("FINDINGS", value=res["findings"], height=150, key="findings_edit")
    impression = st.text_area("IMPRESSION", value=res["impression"], height=90, key="impression_edit")

    a1, a2 = st.columns([1, 1])
    decision = a1.radio("Radiologist decision", ["Accept as is", "Accept with edits", "Reject draft"],
                        horizontal=True)
    reviewer = a2.text_input("Reviewer name")

    edited = (findings.strip() != res["findings"].strip()) or (impression.strip() != res["impression"].strip())
    if decision == "Reject draft":
        st.warning("Draft rejected — no final report will be issued. Re-run with different input "
                   "or write the report manually.")
        code = "rejected"
    elif decision == "Accept as is" and edited:
        st.info("You changed the text; it will be recorded as 'accepted with edits'.")
        code = "edited"
    else:
        code = "edited" if decision == "Accept with edits" else "accepted"

    if st.button("Generate PDF report", disabled=(code == "rejected" or not reviewer.strip())):
        try:
            body = {"result": res, "findings": findings, "impression": impression, "decision": code,
                    "reviewer_name": reviewer, "patient_ref": st.session_state.get("patient_ref", "")}
            r = requests.post(f"{api_url}/report/pdf", json=body, timeout=60)
            if r.status_code == 200:
                st.session_state.pdf_bytes = r.content
            else:
                st.error(f"PDF error {r.status_code}: {r.text[:300]}")
        except requests.exceptions.RequestException as e:
            st.error(f"Could not reach the API: {e}")
    if not reviewer.strip() and code != "rejected":
        st.caption("Enter the reviewer name to enable PDF generation.")
    if st.session_state.get("pdf_bytes"):
        st.download_button("⬇️ Download PDF report", st.session_state.pdf_bytes,
                           file_name="pneumoniadx_report.pdf", mime="application/pdf")
