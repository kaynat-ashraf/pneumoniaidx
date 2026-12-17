"""Light-weight report-quality metrics (no external dependencies)."""
from __future__ import annotations

from pneumoniadx.data.text_preprocess import tokenize


def _lcs(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_l_f1(reference: str, hypothesis: str) -> float:
    r, h = tokenize(reference), tokenize(hypothesis)
    lcs = _lcs(r, h)
    if lcs == 0:
        return 0.0
    p, rec = lcs / len(h), lcs / len(r)
    return 2 * p * rec / (p + rec)


def bleu1(reference: str, hypothesis: str) -> float:
    r, h = tokenize(reference), tokenize(hypothesis)
    if not h:
        return 0.0
    from collections import Counter
    rc, hc = Counter(r), Counter(h)
    overlap = sum(min(c, rc[w]) for w, c in hc.items())
    bp = 1.0 if len(h) >= len(r) else pow(2.718281828, 1 - len(r) / len(h))
    return bp * overlap / len(h)
