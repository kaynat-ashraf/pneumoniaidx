"""Clinical text preprocessing (proposal Section 3): de-identification,
normalisation, section parsing, entity extraction, negation detection and
clinical concept mapping.

Pure Python (re only). The entity extractor is a transparent lexicon + NegEx-style
rule system, which keeps the verification step explainable and testable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# --------------------------------------------------------------------------
# De-identification & normalisation
# --------------------------------------------------------------------------
_DEID_PATTERNS = [
    (re.compile(r"\bX{2,}[- ]years?[- ]old\b", re.I), "adult patient"),  # IU: "XXXX-year-old"
    (re.compile(r"\bX{2,}\b"), ""),                                    # IU X-Ray placeholders
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[EMAIL]"),
    (re.compile(r"\b(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3,4}\)?[\s-]?)\d{3}[\s-]?\d{4}\b"), "[PHONE]"),
    (re.compile(r"\b(?:MRN|ID|Acc(?:ession)?)\s*[:#]?\s*\w{5,}\b", re.I), "[ID]"),
    (re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"), "[DATE]"),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}\b"), "[DATE]"),
    (re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Prof)\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?"), "[NAME]"),
]


def deidentify(text: str) -> str:
    """Remove obvious identifiers (names, dates, phone, email, record numbers)."""
    for pat, repl in _DEID_PATTERNS:
        text = pat.sub(repl, text)
    return re.sub(r"\s{2,}", " ", text).strip()


_ABBREV = [
    (r"\bsob\b", "shortness of breath"),
    (r"\bc/o\b", "complaints of"),
    (r"\bh/o\b", "history of"),
    (r"\bhx\b", "history"),
    (r"\bpt\b", "patient"),
    (r"\bw/\b", "with"),
    (r"\bw/o\b", "without"),
    (r"\b(\d+)\s*(?:yo|y/o|yrs? old)\b", r"\1-year-old"),
    (r"\bcxr\b", "chest x-ray"),
    (r"\bd\b(?=\s*\d)", "days"),
]


def normalize(text: str) -> str:
    """Lower-noise form: expand common clinical abbreviations, tidy whitespace."""
    if not isinstance(text, str):
        return ""
    t = text.strip()
    for pat, rep in _ABBREV:
        t = re.sub(pat, rep, t, flags=re.I)
    t = re.sub(r"\s+", " ", t)
    return t


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*|\d+(?:\.\d+)?", text.lower())


# --------------------------------------------------------------------------
# Section parsing
# --------------------------------------------------------------------------
_SECTION_NAMES = ("indication", "history", "technique", "comparison", "findings", "impression")
_SECTION_RE = re.compile(r"(?im)^\s*(" + "|".join(_SECTION_NAMES) + r")s?\s*[:\-]\s*")


def parse_sections(report: str) -> dict[str, str]:
    """Split a free-text report on headers such as 'FINDINGS:' / 'IMPRESSION:'."""
    out: dict[str, str] = {}
    matches = list(_SECTION_RE.finditer(report))
    if not matches:
        return {"findings": report.strip()}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(report)
        out[m.group(1).lower()] = report[m.end():end].strip()
    if "history" in out and "indication" not in out:
        out["indication"] = out.pop("history")
    return out


# --------------------------------------------------------------------------
# Concept lexicon (clinical concept mapping)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Entity:
    concept: str      # canonical concept, e.g. "pneumonia"
    category: str     # "finding" | "symptom"
    text: str         # surface form in the text
    negated: bool


FINDING_LEXICON = {
    "pneumonia": r"pneumonias?|pneumonic|bronchopneumonia",
    "consolidation": r"consolidat\w*",
    "opacity": r"(?:air[- ]?space\s+)?(?:opacit(?:y|ies)|infiltrat\w*)|air[- ]?space (?:disease|disorder)",
    "pleural_effusion": r"pleural effusions?|effusions?",
    "pneumothorax": r"pneumothora(?:x|ces)",
    "cardiomegaly": r"cardiomegaly|enlarged heart|enlarged cardiac silhouette",
    "edema": r"(?:pulmonary )?edema",
    "atelectasis": r"atelecta\w*",
    "mass": r"masses|mass",
    "nodule": r"nodules?|nodular",
    "fracture": r"fractures?",
    "emphysema": r"emphysema\w*",
}
SYMPTOM_LEXICON = {
    "fever": r"fever\w*|febrile|pyrexia",
    "cough": r"cough\w*",
    "sputum": r"sputum|phlegm|productive",
    "dyspnea": r"shortness of breath|short of breath|dyspn\w*|breathless\w*|sob",
    "chest_pain": r"chest pain|pleuritic|chest tightness",
    "hemoptysis": r"h(?:a)?emoptysis|coughing (?:up )?blood",
    "fatigue": r"fatigue\w*|malaise|weakness|tired\w*",
    "chills": r"chills|rigors|night sweats",
    "wheeze": r"wheez\w*",
    "hypoxia": r"hypox\w*|low oxygen|desaturat\w*",
    "tachypnea": r"tachypn\w*|rapid breathing",
}
PNEUMONIA_SUPPORT = {"pneumonia", "consolidation", "opacity"}
OTHER_FINDINGS = set(FINDING_LEXICON) - PNEUMONIA_SUPPORT

_COMPILED = (
    [(c, "finding", re.compile(r"\b(?:" + p + r")\b", re.I)) for c, p in FINDING_LEXICON.items()]
    + [(c, "symptom", re.compile(r"\b(?:" + p + r")\b", re.I)) for c, p in SYMPTOM_LEXICON.items()]
)

# --------------------------------------------------------------------------
# NegEx-style negation detection
# --------------------------------------------------------------------------
_BOUNDARY = re.compile(r"[.;:\n]|\bbut\b|\bhowever\b|\balthough\b|\bexcept\b|\bapart from\b", re.I)
_PRE_NEG = re.compile(
    r"\b(?:no|not|without|negative for|free of|absence of|absent|denies|denied|denying|"
    r"no evidence of|no sign of|no signs of|never|neither|nor|rule out|ruled out|r/o|resolved)\b",
    re.I)
_UNCERTAIN_EXCL = re.compile(r"\b(?:cannot|can not|can't|unable to|not possible to)\s+(?:rule out|exclude)", re.I)
_POST_NEG = re.compile(
    r"\b(?:(?:is|are|was|were)\s+)?(?:not seen|absent|excluded|unlikely|ruled out|resolved|"
    r"not present|not identified|not evident|negative)\b", re.I)


def _is_negated(text: str, start: int, end: int) -> bool:
    before = text[:start]
    bmatches = list(_BOUNDARY.finditer(before))
    clause = before[bmatches[-1].end():] if bmatches else before
    window = " ".join(clause.split()[-8:])
    if _UNCERTAIN_EXCL.search(window):
        return False
    if _PRE_NEG.search(window):
        return True
    after = text[end:end + 45]
    after = _BOUNDARY.split(after)[0]
    return bool(_POST_NEG.search(after))


def extract_entities(text: str) -> list[Entity]:
    """Find finding/symptom concepts and whether each is negated."""
    text = normalize(text)
    ents: list[Entity] = []
    for concept, cat, rx in _COMPILED:
        for m in rx.finditer(text):
            ents.append(Entity(concept, cat, m.group(0).lower(),
                               _is_negated(text, m.start(), m.end())))
    return ents


def asserted_concepts(text: str, category: str | None = None) -> set[str]:
    """Concepts that are present (not negated) in ``text``."""
    return {e.concept for e in extract_entities(text)
            if not e.negated and (category is None or e.category == category)}


def negated_concepts(text: str, category: str | None = None) -> set[str]:
    present = asserted_concepts(text, category)
    return {e.concept for e in extract_entities(text)
            if e.negated and e.concept not in present and (category is None or e.category == category)}


# --------------------------------------------------------------------------
# Anatomical region mentions in text
# --------------------------------------------------------------------------
_REGION_RE = re.compile(
    r"\b(right|left|bilateral|both)\b[^.;]{0,25}?\b(upper|middle|mid|lower|base|basilar|basal|apical|apex)\b",
    re.I)
_ZONE_MAP = {"upper": "upper", "apical": "upper", "apex": "upper", "middle": "mid", "mid": "mid",
             "lower": "lower", "base": "lower", "basilar": "lower", "basal": "lower"}


def region_from_text(text: str) -> dict | None:
    """First 'side + zone' mention, e.g. 'right lower lobe' -> {'side':'right','zone':'lower'}."""
    m = _REGION_RE.search(text)
    if not m:
        return None
    side = m.group(1).lower()
    side = "bilateral" if side == "both" else side
    return {"side": side, "zone": _ZONE_MAP[m.group(2).lower()]}
