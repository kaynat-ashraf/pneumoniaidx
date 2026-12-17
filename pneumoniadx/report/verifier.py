"""Verification: image-text consistency + unsupported-finding detection
(proposal Objective 'Verification', architecture module 8).

The generated draft is checked against the model evidence (probability and
Grad-CAM region) and the doctor-entered symptoms BEFORE it is shown for review.
All checks are rule based and therefore explainable to the radiologist.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from pneumoniadx.data.text_preprocess import (OTHER_FINDINGS, PNEUMONIA_SUPPORT, asserted_concepts,
                                              region_from_text)

UNCERTAIN_BAND = 0.10   # |prob - threshold| below this => "borderline" warning


@dataclass
class Check:
    name: str
    passed: bool
    severity: str          # "critical" | "warning" | "info"
    detail: str

    def to_dict(self) -> dict:
        return {"name": self.name, "passed": self.passed, "severity": self.severity, "detail": self.detail}


@dataclass
class VerificationResult:
    status: str                      # consistent | needs_review | inconsistent
    checks: list[Check] = field(default_factory=list)
    unsupported_findings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"status": self.status, "checks": [c.to_dict() for c in self.checks],
                "unsupported_findings": self.unsupported_findings}


def verify_report(report_text: str, prob: float, threshold: float,
                  region: dict | None = None, symptoms_text: str = "") -> VerificationResult:
    checks: list[Check] = []
    findings = asserted_concepts(report_text, "finding")
    claims_pneumonia = bool(findings & PNEUMONIA_SUPPORT)
    model_positive = prob >= threshold

    # 1. Pneumonia claim vs classifier probability (critical)
    if claims_pneumonia and not model_positive:
        checks.append(Check("pneumonia_claim_vs_model", False, "critical",
                            f"Report asserts pneumonia-related findings but model probability "
                            f"{prob:.2f} is below the threshold {threshold:.2f}."))
    elif (not claims_pneumonia) and model_positive:
        checks.append(Check("pneumonia_claim_vs_model", False, "critical",
                            f"Model probability {prob:.2f} is above the threshold {threshold:.2f} "
                            f"but the report does not assert pneumonia-related findings."))
    else:
        checks.append(Check("pneumonia_claim_vs_model", True, "critical",
                            "Report statement agrees with the model prediction."))

    # 2. Unsupported findings: other pathologies asserted without any model evidence
    unsupported = sorted(findings & OTHER_FINDINGS)
    checks.append(Check(
        "unsupported_findings", not unsupported, "warning",
        ("No unsupported findings asserted." if not unsupported else
         "Asserted without model support (system evaluates pneumonia only): "
         + ", ".join(u.replace("_", " ") for u in unsupported))))

    # 3. Localisation consistency (report vs Grad-CAM)
    rep_region = region_from_text(report_text)
    if rep_region and region and rep_region["side"] in ("right", "left") \
            and region.get("side") in ("right", "left"):
        ok = rep_region["side"] == region["side"]
        checks.append(Check("localisation_vs_gradcam", ok, "warning",
                            "Report side matches Grad-CAM evidence." if ok else
                            f"Report says {rep_region['side']} but Grad-CAM peaks on the "
                            f"{region['side']} side."))
    else:
        checks.append(Check("localisation_vs_gradcam", True, "info",
                            "No side-specific claim to compare with Grad-CAM."))

    # 4. Symptom grounding: symptoms in the report must come from the doctor's input
    rep_sym = asserted_concepts(report_text, "symptom")
    in_sym = asserted_concepts(symptoms_text or "", "symptom")
    ungrounded = sorted(rep_sym - in_sym)
    checks.append(Check(
        "symptom_grounding", not ungrounded, "warning",
        ("All symptoms in the report come from the entered history." if not ungrounded else
         "Symptoms in the report not found in the entered history: "
         + ", ".join(u.replace("_", " ") for u in ungrounded))))
    unsupported = unsupported + [f"symptom: {u}" for u in ungrounded]

    # 5. Borderline confidence
    if abs(prob - threshold) < UNCERTAIN_BAND:
        checks.append(Check("confidence_band", False, "warning",
                            f"Probability {prob:.2f} is close to the decision threshold "
                            f"{threshold:.2f}; review the image carefully."))
    else:
        checks.append(Check("confidence_band", True, "info", "Prediction is clearly on one side of the threshold."))

    if any(not c.passed and c.severity == "critical" for c in checks):
        status = "inconsistent"
    elif any(not c.passed for c in checks):
        status = "needs_review"
    else:
        status = "consistent"
    return VerificationResult(status, checks, unsupported)
