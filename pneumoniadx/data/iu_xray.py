"""IU X-Ray (Open-I) preparation - the report/history source that replaces
MIMIC-CXR in this project (see docs/DATASET_CHANGE_NOTE.md).

Expected folder (Kaggle "raddar/chest-xrays-indiana-university"):
    data/iu_xray/indiana_reports.csv
    data/iu_xray/indiana_projections.csv
    data/iu_xray/images/...png

    python -m pneumoniadx.data.iu_xray

Outputs train/val/test .jsonl (80/10/10 by study uid) used to fine-tune the
Llama-3 report generator with LoRA. Each record contains the cleaned indication
(= clinical history input), the target report, a report-derived Pneumonia label
and a pseudo "AI evidence" (probability + region) so the LLM learns to condition
its draft on classifier output exactly as it will at inference time.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from pneumoniadx.common import config as C
from pneumoniadx.data.text_preprocess import (PNEUMONIA_SUPPORT, asserted_concepts,
                                              deidentify, normalize, region_from_text)


def _clean(x) -> str:
    return normalize(deidentify(x)) if isinstance(x, str) else ""


def build_records(iu_dir: Path = C.IU_XRAY_DIR) -> pd.DataFrame:
    rep = pd.read_csv(iu_dir / "indiana_reports.csv")
    proj = pd.read_csv(iu_dir / "indiana_projections.csv")
    proj = proj[proj["projection"].str.lower() == "frontal"].drop_duplicates("uid")
    df = rep.merge(proj[["uid", "filename"]], on="uid", how="inner")

    for col in ("indication", "findings", "impression"):
        df[col] = df[col].map(_clean)
    df = df[(df["findings"] != "") | (df["impression"] != "")].copy()
    df["indication"] = df["indication"].replace("", "No clinical history provided.")

    report_text = (df["findings"] + " " + df["impression"]).tolist()
    df["pneumonia_label"] = [int(bool(asserted_concepts(t, "finding") & PNEUMONIA_SUPPORT))
                             for t in report_text]
    regions = [region_from_text(t) if lbl else None
               for t, lbl in zip(report_text, df["pneumonia_label"])]
    df["region"] = [f"{r['side']} {r['zone']} zone" if r else "" for r in regions]

    # pseudo classifier output, deterministic per study
    probs = []
    for uid, lbl in zip(df["uid"], df["pneumonia_label"]):
        r = np.random.default_rng(C.SEED + zlib.crc32(str(uid).encode()))
        probs.append(round(float(r.uniform(0.65, 0.97) if lbl else r.uniform(0.02, 0.35)), 2))
    df["prob"] = probs

    # target text the LLM must learn to write
    def target(row):
        t = []
        if row["findings"]:
            t.append(f"FINDINGS: {row['findings']}")
        if row["impression"]:
            t.append(f"IMPRESSION: {row['impression']}")
        return "\n".join(t)
    df["target"] = df.apply(target, axis=1)
    return df[["uid", "filename", "indication", "prob", "region",
               "pneumonia_label", "target"]].reset_index(drop=True)


def split_and_save(df: pd.DataFrame, out_dir: Path = C.IU_SPLITS_DIR, seed: int = C.SEED):
    from sklearn.model_selection import train_test_split
    uids = df[["uid", "pneumonia_label"]].drop_duplicates("uid")
    strat = uids["pneumonia_label"] if uids["pneumonia_label"].sum() >= 10 else None
    tr, rest = train_test_split(uids, train_size=C.SPLIT_RATIOS[0], random_state=seed, stratify=strat)
    strat2 = rest["pneumonia_label"] if strat is not None and rest["pneumonia_label"].sum() >= 4 else None
    va, te = train_test_split(rest, train_size=0.5, random_state=seed, stratify=strat2)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, part in (("train", tr), ("val", va), ("test", te)):
        sub = df[df["uid"].isin(part["uid"])]
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for rec in sub.to_dict("records"):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        stats[name] = (len(sub), int(sub["pneumonia_label"].sum()))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iu-dir", type=Path, default=C.IU_XRAY_DIR)
    ap.add_argument("--out", type=Path, default=C.IU_SPLITS_DIR)
    a = ap.parse_args()
    df = build_records(a.iu_dir)
    stats = split_and_save(df, a.out)
    for k, (n, pos) in stats.items():
        print(f"{k:5s} studies={n:5d} pneumonia-like={pos}")
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
