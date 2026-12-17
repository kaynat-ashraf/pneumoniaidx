"""Downloadable PDF radiology report (ReportLab) - proposal Objective 4."""
from __future__ import annotations

import base64
import io
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from pneumoniadx.common.config import DISCLAIMER

NAVY, GREY = colors.HexColor("#123a63"), colors.HexColor("#555555")
FINAL_DECISIONS = {"accepted", "edited"}


def _p(text: str, style) -> Paragraph:
    return Paragraph(escape(text or "-").replace("\n", "<br/>"), style)


def _img(b64: str | None, width_cm: float = 7.4):
    if not b64:
        return Paragraph("(image unavailable)", getSampleStyleSheet()["Normal"])
    return Image(io.BytesIO(base64.b64decode(b64)), width=width_cm * cm, height=width_cm * cm)


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(GREY)
    canvas.drawString(1.8 * cm, 1.2 * cm, DISCLAIMER[:150])
    canvas.drawString(1.8 * cm, 0.8 * cm, DISCLAIMER[150:300])
    canvas.drawRightString(A4[0] - 1.8 * cm, 0.8 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(result: dict, findings: str, impression: str, decision: str = "pending",
              reviewer_name: str = "", patient_ref: str = "") -> bytes:
    """Create the PDF and return its bytes.

    ``result`` is the /predict response. ``findings``/``impression`` are the
    (possibly edited) texts approved by the reviewer; ``decision`` is one of
    accepted | edited | rejected | pending.
    """
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=NAVY, fontSize=17, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=NAVY, fontSize=11.5, spaceBefore=8, spaceAfter=3)
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("small", parent=body, fontSize=8, textColor=GREY)
    warn = ParagraphStyle("warn", parent=body, textColor=colors.white, backColor=colors.HexColor("#b3261e"),
                          borderPadding=4, alignment=1)

    is_final = decision in FINAL_DECISIONS
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.5 * cm, bottomMargin=2.0 * cm,
                            title="PneumoniaDx-VL Radiology Report", author="PneumoniaDx-VL")
    el = [Paragraph("PneumoniaDx-VL - Chest X-Ray Report", h1),
          Paragraph(("FINAL REPORT (reviewed by radiologist)" if is_final
                     else "DRAFT - NOT APPROVED BY A RADIOLOGIST"), small), Spacer(1, 4)]
    if result.get("demo"):
        el += [Paragraph("DEMO MODE - models are not trained/loaded; values below are NOT real predictions.", warn),
               Spacer(1, 4)]

    tbl = lambda rows, widths: Table(rows, colWidths=widths, style=TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef3f9")),
        ("FONTSIZE", (0, 0), (-1, -1), 9), ("VALIGN", (0, 0), (-1, -1), "TOP")]))

    age = result.get("age"); sex = result.get("sex")
    el.append(tbl([
        ["Patient reference", _p(patient_ref or "not provided", body)],
        ["Age / Sex", _p(f"{age if age is not None else '-'} / {sex or '-'}", body)],
        ["Clinical history", _p(result.get("symptoms") or "not provided", body)],
        ["Generated", _p(datetime.now().strftime("%Y-%m-%d %H:%M"), body)],
    ], [4 * cm, 13.4 * cm]))

    el.append(Paragraph("Image evidence", h2))
    el.append(Table([[_img(result.get("original_png_b64")), _img(result.get("heatmap_png_b64"))],
                     [Paragraph("Chest X-ray (preprocessed)", small),
                      Paragraph("Grad-CAM evidence overlay", small)]],
                    colWidths=[8.7 * cm, 8.7 * cm]))

    prob = result.get("probability", 0.0)
    el.append(Paragraph("AI assessment", h2))
    el.append(tbl([
        ["Pneumonia probability", _p(f"{prob:.1%}", body)],
        ["Decision threshold", _p(f"{result.get('threshold', 0.5):.2f}", body)],
        ["AI prediction", _p(result.get("prediction", "-"), body)],
        ["Confidence", _p(result.get("confidence", "-"), body)],
        ["Strongest visual evidence", _p(result.get("region_text") or "not localised", body)],
        ["Model configuration", _p(result.get("mode", "-"), body)],
    ], [5.5 * cm, 11.9 * cm]))

    ver = result.get("verification") or {}
    rows = [["Check", "Result", "Detail"]]
    for c in ver.get("checks", []):
        rows.append([_p(c["name"].replace("_", " "), small), _p("PASS" if c["passed"] else "FLAG", small),
                     _p(c["detail"], small)])
    vt = Table(rows, colWidths=[4.2 * cm, 1.6 * cm, 11.6 * cm], repeatRows=1, style=TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef3f9")),
        ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    el.append(KeepTogether([Paragraph(f"Verification status: {ver.get('status', 'n/a').replace('_', ' ')}", h2), vt]))

    el.append(Paragraph("Radiology report", h2))
    el += [Paragraph("<b>FINDINGS</b>", body), _p(findings, body), Spacer(1, 4),
           Paragraph("<b>IMPRESSION</b>", body), _p(impression, body)]

    el.append(Paragraph("Radiologist review", h2))
    el.append(tbl([
        ["Decision", _p(decision.upper(), body)],
        ["Reviewed by", _p(reviewer_name or "not provided", body)],
        ["Signature", _p("\n\n", body)],
    ], [4 * cm, 13.4 * cm]))

    doc.build(el, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
