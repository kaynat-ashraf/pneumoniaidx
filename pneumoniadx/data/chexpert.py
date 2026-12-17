"""CheXpert preparation: Pneumonia label + fixed patient-wise 80/10/10 split.

Torch-free. Usage (after downloading CheXpert-small to data/chexpert):

    python -m pneumoniadx.data.chexpert --uncertain zeros

Design notes
------------
* Only frontal views are kept (the lateral view is a different task).
* The official CheXpert `valid.csv` has just 234 patients, so train+valid are
  pooled and re-split 80/10/10 by PATIENT (stratified on the patient's
  Pneumonia label) to avoid leakage between splits.
* Pneumonia labels: 1 = positive, 0 = negative, -1 = uncertain, blank = not
  mentioned. Policy for uncertain: "zeros" (U-Zeros), "ones" (U-Ones) or
  "drop". Run the ablation with different policies.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pneumoniadx.common import config as C

_PATIENT_RE = re.compile(r"patient(\d+)")


def _find_csv_dir(chexpert_dir: Path) -> Path:
    """Folder that holds train.csv: chexpert_dir itself or one sub-folder below it
    (Stanford's zip extracts to ``CheXpert-v1.0-small/train.csv``)."""
    subdirs = sorted(p for p in chexpert_dir.iterdir() if p.is_dir()) if chexpert_dir.exists() else []
    for d in [chexpert_dir, *subdirs]:
        if (d / "train.csv").exists() or (d / "valid.csv").exists():
            return d
    raise FileNotFoundError(f"No train.csv/valid.csv found in {chexpert_dir} (or its sub-folders)")


def _detect_path_style(chexpert_dir: Path, csv_dir: Path, raw_path: str):
    """Work out how CSV 'Path' values map to files on disk. Returns (strip_first, prefix)
    so that rel_path = prefix / (raw_path or raw_path-without-first-component)."""
    prefix = csv_dir.relative_to(chexpert_dir).as_posix()
    prefix = "" if prefix == "." else prefix
    stripped = raw_path.split("/", 1)[1] if "/" in raw_path else raw_path
    for strip, pre in ((False, ""), (True, ""), (False, prefix), (True, prefix)):
        rel = "/".join(x for x in (pre, stripped if strip else raw_path) if x)
        if (chexpert_dir / rel).exists():
            return strip, pre
    return None


def build_table(chexpert_dir: Path, uncertain: str = "zeros",
                check_files: bool = True) -> pd.DataFrame:
    csv_dir = _find_csv_dir(chexpert_dir)
    frames = [pd.read_csv(csv_dir / n) for n in ("train.csv", "valid.csv") if (csv_dir / n).exists()]
    df = pd.concat(frames, ignore_index=True)

    if "Frontal/Lateral" in df.columns:
        df = df[df["Frontal/Lateral"] == "Frontal"].copy()

    raw = df["Pneumonia"]
    df["uncertain"] = (raw == -1).astype(int)
    if uncertain == "drop":
        df = df[raw != -1].copy()
        raw = df["Pneumonia"]
    label = raw.fillna(0.0)
    label = label.where(label != -1, 1.0 if uncertain == "ones" else 0.0)
    df["label"] = label.astype(int)

    df["patient_id"] = df["Path"].str.extract(_PATIENT_RE, expand=False)
    df = df.dropna(subset=["patient_id"]).copy()

    if check_files:
        # decide the path style once, from the first row, then verify all rows
        style = _detect_path_style(chexpert_dir, csv_dir, df["Path"].iloc[0])
        if style is None:
            raise FileNotFoundError(
                "Images not found. Expected e.g. "
                f"{chexpert_dir / df['Path'].iloc[0]} - check CHEXPERT_DIR / PNEUMONIADX_DATA.")
        strip, pre = style
        rel = df["Path"].str.split("/", n=1).str[-1] if strip else df["Path"]
        df["rel_path"] = (pre + "/" + rel) if pre else rel
        exists = df["rel_path"].map(lambda p: (chexpert_dir / p).exists())
        if (~exists).any():
            print(f"[warn] dropping {(~exists).sum()} rows with missing image files")
        df = df[exists].copy()
    else:
        df["rel_path"] = df["Path"]

    out = pd.DataFrame({
        "rel_path": df["rel_path"],
        "patient_id": df["patient_id"],
        "label": df["label"],
        "uncertain": df["uncertain"],
        "sex": df.get("Sex", pd.Series("Unknown", index=df.index)),
        "age": df.get("Age", pd.Series(np.nan, index=df.index)),
        "ap_pa": df.get("AP/PA", pd.Series("", index=df.index)),
    })
    return out.reset_index(drop=True)


def assign_splits(df: pd.DataFrame, ratios=C.SPLIT_RATIOS, seed: int = C.SEED) -> pd.DataFrame:
    """Patient-wise stratified split into train/val/test (80/10/10 by default)."""
    assert abs(sum(ratios) - 1.0) < 1e-6, "split ratios must sum to 1"
    pat = df.groupby("patient_id")["label"].max().reset_index()
    tr, rest = train_test_split(pat, train_size=ratios[0], random_state=seed,
                                stratify=pat["label"])
    val_frac = ratios[1] / (ratios[1] + ratios[2])
    va, te = train_test_split(rest, train_size=val_frac, random_state=seed,
                              stratify=rest["label"])
    mapping = {**{p: "train" for p in tr["patient_id"]},
               **{p: "val" for p in va["patient_id"]},
               **{p: "test" for p in te["patient_id"]}}
    df = df.copy()
    df["split"] = df["patient_id"].map(mapping)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("split").agg(images=("label", "size"),
                                patients=("patient_id", "nunique"),
                                pneumonia=("label", "sum"))
    g["pos_rate_%"] = (100 * g["pneumonia"] / g["images"]).round(2)
    return g


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chexpert-dir", type=Path, default=C.CHEXPERT_DIR)
    ap.add_argument("--out", type=Path, default=C.CHEXPERT_SPLITS_CSV)
    ap.add_argument("--uncertain", choices=["zeros", "ones", "drop"], default="zeros")
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()

    df = assign_splits(build_table(a.chexpert_dir, a.uncertain), seed=a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(summarize(df).to_string())
    print(f"\nSaved {len(df)} rows -> {a.out}")


if __name__ == "__main__":
    main()
