"""Synthetic clinical-symptom notes for CheXpert images.

WHY: public CheXpert has no clinical history/reports, but the proposal needs a
text branch fused with the image. We therefore generate a plausible, *noisy*
symptom note per image from its Pneumonia label.

LIMITATION (state this in the thesis): the note is correlated with the label by
construction, so any gain of "multimodal over image-only" measured with these
notes demonstrates that the fusion architecture can exploit text, NOT real-world
clinical benefit. Real history notes (e.g. IU X-Ray indications, or MIMIC-CXR
if access is ever obtained) are needed for a clinical claim.

The noise rates below are deliberately high so the text is informative but far
from a perfect predictor.
"""
from __future__ import annotations

import numpy as np

# (symptom phrase, probability when pneumonia is present)
_PNEUMONIA_SYMPTOMS = [
    ("fever", 0.70), ("productive cough", 0.50), ("dry cough", 0.25),
    ("shortness of breath", 0.55), ("pleuritic chest pain", 0.30),
    ("chills", 0.30), ("fatigue", 0.35), ("rapid breathing", 0.25),
]
# symptoms/indications seen in patients WITHOUT pneumonia
_NEGATIVE_INDICATIONS = [
    "routine pre-operative screening", "follow-up chest x-ray", "chest pain",
    "mild cough", "palpitations", "shortness of breath", "fatigue",
    "line placement check", "no respiratory complaints", "history of smoking",
]
_NONSPECIFIC = ["mild cough", "fatigue", "shortness of breath", "malaise"]
_PNEUMONIA_SYMPTOM_PROB_FOR_NEGATIVES = 0.12   # a negative patient may still have fever, etc.


def generate_symptoms(label: int, rng: np.random.Generator, age=None, sex=None) -> str:
    parts: list[str] = []
    if label == 1:
        for phrase, p in _PNEUMONIA_SYMPTOMS:
            if rng.random() < p:
                parts.append(phrase)
        if not parts and rng.random() < 0.85:
            parts.append(str(rng.choice(_NONSPECIFIC)))      # 15% fully uninformative
    else:
        n = int(rng.choice([1, 1, 2]))
        parts.extend(rng.choice(_NEGATIVE_INDICATIONS, size=n, replace=False).tolist())
        for phrase, _ in _PNEUMONIA_SYMPTOMS[:2]:            # fever / cough lookalikes
            if rng.random() < _PNEUMONIA_SYMPTOM_PROB_FOR_NEGATIVES:
                parts.append(phrase)
        parts = list(dict.fromkeys(parts))
    if not parts:
        parts = ["no specific complaints documented"]

    who = "Patient"
    try:
        if age is not None and not np.isnan(float(age)) and 0 < float(age) < 110:
            who = f"{int(float(age))}-year-old"
            who += f" {str(sex).lower()}" if str(sex).lower() in ("male", "female") else " patient"
    except (TypeError, ValueError):
        pass
    days = int(rng.integers(1, 10))
    joined = ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]
    if label == 1 or rng.random() < 0.5:
        return f"{who} presenting with {joined} for {days} days."
    return f"{who} referred for chest x-ray. Clinical history: {joined}."
