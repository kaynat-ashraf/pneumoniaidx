"""Build a small, enriched, resized subset of CheXpert Plus (Stanford AIMI, Redivis).

Run on Google Colab (needs ``pip install redivis`` and a Redivis login with access
to the CheXpert Plus dataset)::

    python -m pneumoniadx.data.chexpert_plus_subset \
        --ref-df "<df_chexpert_plus_240401 reference>" \
        --ref-labels "<CheXpert Labels reference>" \
        --ref-png "<PNG_train reference>" --out /content/drive/MyDrive/pneumoniadx/data/chexpert_plus_subset

What it does
------------
1. Reads the metadata table (report sections, age, sex, ...) and keeps frontal
   *train* images (the Redivis PNG_valid table has only 234 images).
2. Reads the official CheXbert labels computed on the report *impression*
   (``impression_fixed.json``, NDJSON) -> Pneumonia 1 / 0 / -1(uncertain) / blank.
3. Samples an ENRICHED subset: pneumonia-positives, uncertain, explicit negatives
   (report says "no pneumonia"), hard negatives (other abnormal findings) and easy
   negatives. At most ``max_per_patient`` images per patient.
4. Splits 80/10/10 PATIENT-wise (stratified on "patient has a positive study").
5. Streams every image: download -> grayscale -> resize ``img_side`` -> save -> delete
   the original. Resumable: existing output images are skipped.
6. Writes ``manifest.csv`` (+ ``meta.json``) next to ``images/``.

The pure functions below (parsing, sampling, splitting) are torch/redivis free and
unit-tested; the Redivis calls are isolated in ``run()``.

DATA-USE NOTE: manifest.csv contains de-identified report text. Keep it on private
storage (Drive); never commit it or the images to GitHub.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from pneumoniadx.common import config as C

KEY_RE = re.compile(r"patient(\d+)/study(\d+)/view(\d+)")

LABELS14 = ["No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity",
            "Lung Lesion", "Edema", "Consolidation", "Pneumonia", "Atelectasis",
            "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices"]
_LNORM = {l.lower(): l for l in LABELS14}
OTHER_ABNORMAL = ["Lung Opacity", "Edema", "Consolidation", "Atelectasis",
                  "Pleural Effusion", "Cardiomegaly"]
TEXT_COLS = ["section_clinical_history", "section_history", "section_comparison",
             "section_technique", "section_findings", "section_impression", "section_narrative"]


def key_of(s) -> str | None:
    """'train/patient00012/study3/view1_frontal.jpg' -> 'p00012_s3_v1' (ext-independent)."""
    m = KEY_RE.search(str(s))
    return "p{}_s{}_v{}".format(*m.groups()) if m else None


# --------------------------------------------------------------------------
# labels (NDJSON)
# --------------------------------------------------------------------------
def _flat(o, name=""):
    if isinstance(o, dict):
        for k, v in o.items():
            if KEY_RE.search(str(k)):
                yield "__key__", k
            yield from _flat(v, str(k))
    else:
        yield name, o


def _to_num(v) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return np.nan
    return np.nan if x != x else x


def parse_label_lines(lines: Iterable[str]) -> pd.DataFrame:
    """NDJSON lines -> DataFrame[key + 14 CheXbert columns]; 1 / 0 / -1, NaN = blank.
    Tolerates flat records ({path_to_image:..., Pneumonia:...}) and {path: {labels}}."""
    recs = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        key, labs = None, {}
        for nm, v in _flat(json.loads(line)):
            if key is None and nm == "__key__":
                key = key_of(v)
            elif key is None and isinstance(v, str) and KEY_RE.search(v):
                key = key_of(v)
            if nm.strip().lower() in _LNORM:
                labs[_LNORM[nm.strip().lower()]] = v
        if key and labs:
            labs["key"] = key
            recs.append(labs)
    if not recs:
        raise ValueError("No label records with a patient/study/view image path found")
    lab = pd.DataFrame(recs).drop_duplicates("key")
    for c in LABELS14:
        if c in lab.columns:
            lab[c] = lab[c].map(_to_num)
    if "Pneumonia" not in lab.columns:
        raise ValueError("'Pneumonia' column missing from labels file")
    return lab


def load_labels(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        return parse_label_lines(f)


def merge_metadata_labels(df: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
    """Frontal *train* rows of the metadata table joined with labels; adds ``key``/``label``."""
    df = df.rename(columns={"split": "official_split"}).copy()
    df["key"] = df["path_to_image"].map(key_of)
    if df["key"].isna().any():
        raise ValueError("path_to_image does not match patientN/studyN/viewN")
    df = df[(df["frontal_lateral"] == "Frontal") & df["path_to_image"].astype(str).str.startswith("train")]
    m = df.merge(lab, on="key", how="inner")
    if m.empty:
        raise ValueError("metadata x labels join is empty (keys do not match)")
    m["label"] = m["Pneumonia"].fillna(0.0).astype(int)   # blank = not mentioned = negative
    return m


# --------------------------------------------------------------------------
# sampling + patient-wise split
# --------------------------------------------------------------------------
def _pick(sub: pd.DataFrame, n: int, seed: int, max_per_patient: int) -> pd.DataFrame:
    sub = sub.sample(frac=1, random_state=seed)
    return sub.groupby("deid_patient_id", sort=False).head(max_per_patient).head(n)


def select_subset(m: pd.DataFrame, n_pos: int, n_unc: int, n_neg: int,
                  max_per_patient: int = 2, seed: int = C.SEED) -> pd.DataFrame:
    others = [c for c in OTHER_ABNORMAL if c in m.columns]
    explicit = m[m["Pneumonia"] == 0]
    blank = m[m["Pneumonia"].isna()]
    hard = blank[(blank[others] == 1).any(axis=1)] if others else blank.iloc[0:0]
    easy = blank.drop(hard.index)
    n_exp, n_hard = int(n_neg * 0.3), int(n_neg * 0.35)
    parts = [
        _pick(m[m["label"] == 1], n_pos, seed, max_per_patient).assign(neg_type="pos"),
        _pick(m[m["label"] == -1], n_unc, seed, max_per_patient).assign(neg_type="uncertain"),
        _pick(explicit, n_exp, seed, max_per_patient).assign(neg_type="explicit_neg"),
        _pick(hard, n_hard, seed, max_per_patient).assign(neg_type="hard_blank"),
        _pick(easy, n_neg - n_exp - n_hard, seed, max_per_patient).assign(neg_type="easy_blank"),
    ]
    sel = pd.concat(parts).drop_duplicates("key")
    # global per-patient cap (buckets are in priority order: positives first)
    sel = sel.groupby("deid_patient_id", sort=False).head(max_per_patient)
    return sel.reset_index(drop=True)


def assign_patient_splits(sel: pd.DataFrame, ratios=C.SPLIT_RATIOS, seed: int = C.SEED) -> pd.DataFrame:
    """Patient-wise stratified split: a patient is 'positive' if any selected study is."""
    assert abs(sum(ratios) - 1.0) < 1e-6
    pat = sel.groupby("deid_patient_id")["label"].max().rename("pos").reset_index()
    pat["pos"] = pat["pos"] == 1
    rng = np.random.RandomState(seed)
    mapping = {}
    for _, g in pat.groupby("pos"):
        ids = np.array(g["deid_patient_id"].astype(str).tolist())
        rng.shuffle(ids)
        a = int(round(len(ids) * ratios[0]))
        b = int(round(len(ids) * (ratios[0] + ratios[1])))
        for i, p in enumerate(ids):
            mapping[p] = "train" if i < a else ("val" if i < b else "test")
    sel = sel.copy()
    sel["split"] = sel["deid_patient_id"].astype(str).map(mapping)
    return sel


def manifest_frame(sel: pd.DataFrame) -> pd.DataFrame:
    sel = sel.copy()
    sel["image"] = "images/" + sel["key"] + ".png"
    cols = (["key", "image", "deid_patient_id", "split", "label", "neg_type", "official_split",
             "ap_pa", "age", "sex"] + [c for c in LABELS14 if c in sel.columns]
            + [c for c in TEXT_COLS if c in sel.columns])
    return sel[[c for c in cols if c in sel.columns]]


# --------------------------------------------------------------------------
# Redivis part (Colab only, not unit-tested)
# --------------------------------------------------------------------------
def run(ref_df: str, ref_labels: str, ref_png: str, out: Path, n_pos: int, n_unc: int,
        n_neg: int, max_per_patient: int, img_side: int, workers: int, seed: int,
        labels_json: Path, tmp: Path) -> pd.DataFrame:
    import os
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import redivis
    from PIL import Image
    try:
        from tqdm.auto import tqdm
    except Exception:  # pragma: no cover
        tqdm = lambda x, **k: x  # noqa: E731

    Image.MAX_IMAGE_PIXELS = None
    if str(out).replace("\\", "/").startswith("/content/drive") and not os.path.ismount("/content/drive"):
        raise RuntimeError("Output is on Google Drive but Drive is not mounted: run "
                           "drive.mount('/content/drive') first, otherwise the files are lost "
                           "when the Colab runtime resets.")
    (out / "images").mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)

    print("loading metadata table ...")
    df = redivis.table(ref_df).to_pandas_dataframe()
    if not labels_json.exists():
        print("downloading impression_fixed.json ...")
        files = {f.name: f for f in redivis.table(ref_labels).list_files()}
        files["impression_fixed.json"].download(str(labels_json))
    lab = load_labels(labels_json)
    m = merge_metadata_labels(df, lab)
    del df
    print(f"pool (frontal train): pos {(m.label == 1).sum()} | unc {(m.label == -1).sum()} | "
          f"explicit-neg {(m.Pneumonia == 0).sum()} | blank {m.Pneumonia.isna().sum()}")

    sel = assign_patient_splits(select_subset(m, n_pos, n_unc, n_neg, max_per_patient, seed), seed=seed)
    print(f"selected {len(sel)} images / {sel.deid_patient_id.nunique()} patients")
    print(sel.groupby(["split", "label"]).size().unstack(fill_value=0))

    png_tbl = redivis.table(ref_png)
    pidx = png_tbl.to_pandas_dataframe()
    pidx["key"] = pidx["file_name"].map(key_of)
    name_of = dict(zip(pidx["key"], pidx["file_name"]))
    id_of = dict(zip(pidx["key"], pidx["file_id"]))
    sel = sel[sel["key"].isin(name_of)].copy()

    def fetch_once(key: str) -> None:
        outp = out / "images" / f"{key}.png"
        if outp.exists():
            return
        tmpf = tmp / f"{key}.png"
        try:                                   # new API: file by name
            png_tbl.file(name_of[key]).download(str(tmpf), overwrite=True)
        except Exception:                      # older API: file by id
            png_tbl.file(id_of[key]).download(str(tmpf), overwrite=True)
        im = Image.open(tmpf).convert("L").resize((img_side, img_side), Image.LANCZOS)
        im.save(outp, optimize=True)
        os.remove(tmpf)

    first = sel["key"].iloc[0]
    t0 = time.time()
    fetch_once(first)                          # fail fast with a full traceback
    print(f"first image OK ({time.time() - t0:.1f}s)")

    def fetch(key):
        err = None
        for a in range(3):
            try:
                fetch_once(key)
                return key, None
            except Exception as e:             # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:160]}"
                time.sleep(2 * (a + 1))
        return key, err

    fails = {}
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch, k) for k in sel["key"]]
        for fu in tqdm(as_completed(futs), total=len(futs)):
            k, e = fu.result()
            if e:
                fails[k] = e
    print(f"download time: {time.time() - t0:.0f}s | failed: {len(fails)} {list(fails.values())[:3]}")

    ok = sel[sel["key"].map(lambda k: (out / "images" / f"{k}.png").exists())]
    man = manifest_frame(ok)
    man.to_csv(out / "manifest.csv", index=False)
    (out / "meta.json").write_text(json.dumps({
        "label_coding": "chexpert(1/0/-1/blank)", "n": int(len(man)), "img_side": img_side,
        "seed": seed, "n_pos": n_pos, "n_unc": n_unc, "n_neg": n_neg}))
    print(f"DONE: {len(man)} images -> {out}")
    print(man.groupby(["split", "label"]).size().unstack(fill_value=0))
    return man


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref-df", required=True)
    ap.add_argument("--ref-labels", required=True)
    ap.add_argument("--ref-png", required=True)
    ap.add_argument("--out", type=Path, default=C.CHEXPLUS_DIR)
    ap.add_argument("--n-pos", type=int, default=2000)
    ap.add_argument("--n-unc", type=int, default=300)
    ap.add_argument("--n-neg", type=int, default=3000)
    ap.add_argument("--max-per-patient", type=int, default=2)
    ap.add_argument("--img-side", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--labels-json", type=Path, default=Path("/content/impression_fixed.json"))
    ap.add_argument("--tmp", type=Path, default=Path("/content/_dl_tmp"))
    ap.add_argument("--test", action="store_true", help="tiny run (20/10/30 images)")
    a = ap.parse_args()
    if a.test:
        a.n_pos, a.n_unc, a.n_neg = 20, 10, 30
    run(a.ref_df, a.ref_labels, a.ref_png, a.out, a.n_pos, a.n_unc, a.n_neg, a.max_per_patient,
        a.img_side, a.workers, a.seed, a.labels_json, a.tmp)


if __name__ == "__main__":
    main()
