"""Automated radiology report drafting.

Two back ends behind one interface:
  * LLM: Llama-3 + LoRA adapter (full system, needs a GPU)
  * Template: deterministic, evidence-only text (fallback / baseline / demo)

Whatever the back end, the draft goes through ``verifier.verify_report`` and the
radiologist before anything is finalised.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from pneumoniadx.data.text_preprocess import tokenize
from pneumoniadx.models.llm import build_prompt


@dataclass
class ReportDraft:
    findings: str
    impression: str
    source: str            # "llm" | "template"

    @property
    def text(self) -> str:
        return f"FINDINGS: {self.findings}\nIMPRESSION: {self.impression}"

    def to_dict(self) -> dict:
        return {"findings": self.findings, "impression": self.impression, "source": self.source}


def confidence_word(prob: float, threshold: float) -> str:
    d = abs(prob - threshold)
    return "high" if d >= 0.30 else ("moderate" if d >= 0.15 else "low")


def template_report(prob: float, threshold: float, region_text: str | None,
                    symptoms: str = "") -> ReportDraft:
    pos = prob >= threshold
    conf = confidence_word(prob, threshold)
    hx = f" Clinical history: {symptoms.strip()}" if symptoms and symptoms.strip() else ""
    if pos:
        where = f" with the strongest visual evidence in the {region_text}" if region_text else ""
        findings = (f"AI analysis of the frontal chest radiograph suggests a pneumonia-related "
                    f"airspace opacity (probability {prob:.0%}, {conf} confidence){where}."
                    f"{hx} Other thoracic findings were not evaluated by this system.")
        impression = ("Findings suggestive of pneumonia. Correlation with clinical and laboratory "
                      "findings and radiologist confirmation are required.")
    else:
        findings = (f"AI analysis of the frontal chest radiograph does not suggest a pneumonia-related "
                    f"airspace opacity (probability {prob:.0%}, {conf} confidence).{hx} "
                    f"Other thoracic findings were not evaluated by this system.")
        impression = ("No AI-detected evidence of pneumonia. This does not exclude disease; "
                      "radiologist review is required.")
    return ReportDraft(findings, impression, "template")


def parse_generated(text: str) -> ReportDraft:
    """Split model output on FINDINGS:/IMPRESSION: (tolerates missing headers)."""
    text = text.strip()
    m = re.search(r"FINDINGS\s*:\s*(.*?)(?:IMPRESSION\s*:\s*(.*))?$", text, re.S | re.I)
    if m:
        return ReportDraft(m.group(1).strip(), (m.group(2) or "").strip(), "llm")
    return ReportDraft(text, "", "llm")


def is_degenerate(draft: ReportDraft) -> bool:
    """True for empty, too-short or looping LLM output (e.g. '. . . .' or one repeated word)."""
    words = tokenize(draft.findings + " " + draft.impression)
    return len(draft.findings) < 20 or len(words) < 5 or len(set(words)) < 4


class ReportGenerator:
    def __init__(self, model=None, tokenizer=None):
        self.model, self.tok = model, tokenizer

    @property
    def uses_llm(self) -> bool:
        return self.model is not None

    def generate(self, prob: float, threshold: float, region_text: str | None,
                 symptoms: str) -> ReportDraft:
        if not self.uses_llm:
            return template_report(prob, threshold, region_text, symptoms)
        from pneumoniadx.models.llm import generate_text
        raw = generate_text(self.model, self.tok, build_prompt(symptoms, prob, region_text))
        draft = parse_generated(raw)
        if is_degenerate(draft):            # empty / repetitive generation -> safe fallback
            return template_report(prob, threshold, region_text, symptoms)
        return draft
