"""Collect test metrics of every trained model into one ablation table
(proposal 8: image-only vs multimodal, alternative fusion mechanisms).

    python -m pneumoniadx.evaluation.ablation
"""
from __future__ import annotations

import json

import pandas as pd

from pneumoniadx.common import config as C

ROWS = [
    ("DenseNet121 image-only (stage 1 head)", "vision_test_metrics.json"),
    ("Fusion: image-only tokens", "fusion_image_only_test_metrics.json"),
    ("Fusion: concat image+text", "fusion_concat_test_metrics.json"),
    ("Fusion: cross-attention (primary)", "fusion_cross_attention_test_metrics.json"),
]
COLS = ["auc_roc", "accuracy", "precision", "recall", "f1", "sensitivity", "specificity"]


def main() -> None:
    recs = []
    for name, fn in ROWS:
        p = C.OUTPUT_DIR / fn
        if p.exists():
            m = json.loads(p.read_text())
            recs.append({"model": name, **{c: round(m[c], 4) for c in COLS}})
    if not recs:
        print("No metrics found in", C.OUTPUT_DIR); return
    df = pd.DataFrame(recs)
    df.to_csv(C.OUTPUT_DIR / "ablation_table.csv", index=False)
    print(df.to_markdown(index=False) if hasattr(df, "to_markdown") and _has_tabulate() else df.to_string(index=False))


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
