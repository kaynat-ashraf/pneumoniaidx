"""CheXpert Plus subset -> training tables (torch-free).

Input : ``<CHEXPLUS_DIR>/manifest.csv`` + ``images/`` made by
        ``python -m pneumoniadx.data.chexpert_plus_subset``.
Output:
  * ``data/processed/chexpert_splits.csv``   - image-level table for DenseNet / fusion
        (rel_path, patient_id, label, uncertain, sex, age, ap_pa, history, split)
  * ``data/processed/chexpert_plus_reports/{train,val,test}.jsonl`` - report records
        for Llama-3 LoRA (indication, prob, region, pneumonia_label, target)

    python -m pneumoniadx.data.chexpert_plus --uncertain zeros

Design notes
------------
* Splits come from the manifest (already PATIENT-wise 80/10/10); nothing is re-split.
* Uncertain (-1) Pneumonia labels follow ``--uncertain`` (zeros / ones / drop) for
  TRAIN. For val/test they are dropped by default (``--eval-uncertain drop``) so the
  reported metrics are computed on certain labels only; use ``--eval-uncertain policy``
  to apply the same policy to all splits.
* ``history`` is the REAL clinical-history section of the report (de-identified and
  normalised) - it replaces the synthetic symptom notes of the earlier design.
* The reports (FINDINGS / IMPRESSION) are the real training targets of the report
  generator, replacing the MIMIC-CXR / IU X-Ray data.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from pneumoniadx.common import config as C
from pneumoniadx.data.text_preprocess import (deidentify, normalize, parse_sections,
                                              region_from_text)

NO_HISTORY = "No clinical history provided."


def _clean(x) -> str:
    return normalize(deidentify(x)) if isinstance(x, str) else ""


def load_manifest(chexplus_dir: Path = C.CHEXPLUS_DIR) -> pd.DataFrame:
    path = Path(chexplus_dir) / "manifest.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it first: python -m pneumoniadx.data.chexpert_plus_subset")
    m = pd.read_csv(path)
    need = {"key", "image", "deid_patient_id", "split", "label"}
    if need - set(m.columns):
        raise ValueError(f"manifest.csv is missing columns: {sorted(need - set(m.columns))}")
    return m


def clinical_history(row) -> str:
    """Real 'clinical history' text of the report (first non-empty section)."""
    for col in ("section_clinical_history", "section_history"):
        t = _clean(row.get(col))
        if t:
            return t
    return ""


def build_splits_table(m: pd.DataFrame, uncertain: str = "zeros",
                       eval_uncertain: str = "drop") -> pd.DataFrame:
    """Manifest -> table consumed by ``ChestXrayDataset`` / ``load_split``."""
    if uncertain not in ("zeros", "ones", "drop") or eval_uncertain not in ("drop", "policy"):
        raise ValueError("uncertain in {zeros,ones,drop}; eval_uncertain in {drop,policy}")
    m = m.copy()
    m["uncertain"] = (m["label"] == -1).astype(int)

    drop = (m["uncertain"] == 1) & ((uncertain == "drop")
                                    | ((eval_uncertain == "drop") & m["split"].isin(["val", "test"])))
    m = m[~drop].copy()
    m["label"] = np.where(m["uncertain"] == 1, 1 if uncertain == "ones" else 0, m["label"]).astype(int)

    out = pd.DataFrame({
        "rel_path": m["image"].astype(str),
        "patient_id": m["deid_patient_id"].astype(str),
        "label": m["label"],
        "uncertain": m["uncertain"],
        "sex": m["sex"] if "sex" in m else "Unknown",
        "age": pd.to_numeric(m["age"], errors="coerce") if "age" in m else np.nan,
        "ap_pa": m["ap_pa"] if "ap_pa" in m else "",
        "history": [clinical_history(r) for r in m.to_dict("records")],
        "split": m["split"],
    })
    return out.reset_index(drop=True)


def _report_target(row) -> tuple[str, str, str]:
    """-> (findings, impression, target). Falls back to the narrative section."""
    f, i = _clean(row.get("section_findings")), _clean(row.get("section_impression"))
    if not f and not i:
        parts = parse_sections(_clean(row.get("section_narrative")))
        f, i = parts.get("findings", ""), parts.get("impression", "")
    t = []
    if f:
        t.append(f"FINDINGS: {f}")
    if i:
        t.append(f"IMPRESSION: {i}")
    return f, i, "\n".join(t)


def build_report_records(m: pd.DataFrame) -> pd.DataFrame:
    """One record per study image with a usable report and a CERTAIN pneumonia label."""
    rows = []
    for r in m.to_dict("records"):
        if r["label"] not in (0, 1):                       # skip uncertain
            continue
        f, i, target = _report_target(r)
        if not target:
            continue
        pos = int(r["label"] == 1)
        reg = region_from_text(f"{f} {i}") if pos else None
        rng = np.random.default_rng(C.SEED + zlib.crc32(str(r["key"]).encode()))
        # pseudo classifier evidence, deterministic per image (same idea as before)
        prob = round(float(rng.uniform(0.65, 0.97) if pos else rng.uniform(0.02, 0.35)), 2)
        rows.append({"uid": r["key"], "filename": r["image"],
                     "indication": clinical_history(r) or NO_HISTORY,
                     "prob": prob,
                     "region": f"{reg['side']} {reg['zone']} zone" if reg else "",
                     "pneumonia_label": pos, "target": target, "split": r["split"]})
    return pd.DataFrame(rows)


def save_report_records(rec: pd.DataFrame, out_dir: Path = C.CHEXPLUS_REPORTS_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for s in ("train", "val", "test"):
        sub = rec[rec["split"] == s]
        with open(out_dir / f"{s}.jsonl", "w", encoding="utf-8") as f:
            for r in sub.drop(columns="split").to_dict("records"):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[s] = (len(sub), int(sub["pneumonia_label"].sum()))
    return stats


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("split").agg(images=("label", "size"), patients=("patient_id", "nunique"),
                                pneumonia=("label", "sum"))
    g["pos_rate_%"] = (100 * g["pneumonia"] / g["images"]).round(2)
    return g


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chexplus-dir", type=Path, default=C.CHEXPLUS_DIR)
    ap.add_argument("--out", type=Path, default=C.CHEXPERT_SPLITS_CSV)
    ap.add_argument("--reports-out", type=Path, default=C.CHEXPLUS_REPORTS_DIR)
    ap.add_argument("--uncertain", choices=["zeros", "ones", "drop"], default="zeros")
    ap.add_argument("--eval-uncertain", choices=["drop", "policy"], default="drop")
    a = ap.parse_args()

    m = load_manifest(a.chexplus_dir)
    df = build_splits_table(m, a.uncertain, a.eval_uncertain)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(summarize(df).to_string())
    print(f"history available for {(df['history'] != '').mean():.0%} of images")
    print(f"saved {len(df)} rows -> {a.out}  (image root: {a.chexplus_dir})")

    rec = build_report_records(m)
    for s, (n, pos) in save_report_records(rec, a.reports_out).items():
        print(f"reports {s:5s} n={n:5d} pneumonia={pos}")
    print(f"saved report records -> {a.reports_out}")


if __name__ == "__main__":
    main()
