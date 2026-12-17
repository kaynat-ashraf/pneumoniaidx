"""API + PDF integration tests, run in DEMO mode (no weights needed)."""
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from pneumoniadx.inference.pipeline import PneumoniaDxPipeline
from pneumoniadx.report.pdf_report import build_pdf


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(PneumoniaDxPipeline(force_demo=True))) as c:
        yield c


def _predict(client, data, name="x.png", **form):
    return client.post("/predict", files={"file": (name, data, "image/png")}, data=form)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["mode"] == "demo"


def test_predict_ok_png_and_jpg(client, png_bytes, jpg_bytes):
    r = _predict(client, png_bytes, symptoms="fever and productive cough for 4 days", age="54", sex="male")
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["demo"] is True and 0 <= j["probability"] <= 1
    assert j["verification"]["status"] in {"consistent", "needs_review", "inconsistent"}
    assert j["original_png_b64"] and j["heatmap_png_b64"] and j["findings"]
    assert j["timings"]["total_s"] < 2.0
    assert _predict(client, jpg_bytes, "a.jpg").status_code == 200


def test_predict_is_deterministic(client, png_bytes):
    a = _predict(client, png_bytes).json()["probability"]
    b = _predict(client, png_bytes).json()["probability"]
    assert a == b


@pytest.mark.parametrize("kwargs,status", [
    (dict(data=b"", name="x.png"), 400),
    (dict(data=b"not an image", name="x.png"), 400),
    (dict(data=b"abc", name="x.txt"), 415),
])
def test_predict_input_validation(client, kwargs, status):
    assert _predict(client, kwargs["data"], kwargs["name"]).status_code == status


def test_predict_field_validation(client, png_bytes):
    assert _predict(client, png_bytes, age="500").status_code == 422
    assert _predict(client, png_bytes, sex="robot").status_code == 422
    assert _predict(client, png_bytes, symptoms="x" * 2500).status_code == 422


def test_pdf_endpoint_and_content(client, png_bytes):
    res = _predict(client, png_bytes, symptoms="cough").json()
    body = {"result": res, "findings": res["findings"], "impression": res["impression"],
            "decision": "accepted", "reviewer_name": "Dr Test", "patient_ref": "CASE-1"}
    r = client.post("/report/pdf", json=body)
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    assert r.content[:5] == b"%PDF-" and len(r.content) > 5000


def test_pdf_rejects_bad_decision(client, png_bytes):
    res = _predict(client, png_bytes).json()
    r = client.post("/report/pdf", json={"result": res, "findings": "x", "decision": "maybe"})
    assert r.status_code == 422


def test_build_pdf_draft_and_demo_banner(client, png_bytes):
    res = _predict(client, png_bytes).json()
    pdf = build_pdf(res, "Findings text with <tags> & ampersand", "Impr", decision="rejected")
    assert pdf[:5] == b"%PDF-"
