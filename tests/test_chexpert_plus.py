import json

import cv2
import numpy as np
import pandas as pd
import pytest

from pneumoniadx.data import chexpert_plus as cp
from pneumoniadx.data import chexpert_plus_subset as sub
from pneumoniadx.data.dataset import ChestXrayDataset


def _meta(n_patients=300):
    rng = np.random.default_rng(1)
    rows = []
    for p in range(1, n_patients + 1):
        for s in (1, 2, 3):
            rows.append({"path_to_image": f"train/patient{p:05d}/study{s}/view1_frontal.jpg",
                         "frontal_lateral": "Frontal", "ap_pa": "AP", "deid_patient_id": f"hash{p}",
                         "split": "train", "age": 60, "sex": "Male",
                         "section_clinical_history": "XXXX-year-old with cough and fever" if rng.random() < .6 else None,
                         "section_history": None,
                         "section_findings": "There is a right lower lobe opacity.",
                         "section_impression": "Findings consistent with pneumonia.",
                         "section_narrative": None})
        rows.append({"path_to_image": f"train/patient{p:05d}/study1/view2_lateral.jpg",
                     "frontal_lateral": "Lateral", "ap_pa": None, "deid_patient_id": f"hash{p}",
                     "split": "train", "age": 60, "sex": "Male"})
    return pd.DataFrame(rows)


def _labels_lines(meta, fmt="flat"):
    rng = np.random.default_rng(2)
    lines = []
    for path in meta["path_to_image"]:
        v = rng.choice([1.0, 0.0, -1.0, None], p=[.2, .15, .15, .5])
        labs = {"Pneumonia": v, "Lung Opacity": 1.0 if rng.random() < .3 else None, "No Finding": None}
        rec = {"path_to_image": path, **labs} if fmt == "flat" else {path: labs}
        lines.append(json.dumps(rec))
    return lines


@pytest.mark.parametrize("fmt", ["flat", "wrapped"])
def test_parse_labels_both_layouts(fmt):
    lab = sub.parse_label_lines(_labels_lines(_meta(5), fmt))
    assert {"key", "Pneumonia", "Lung Opacity"} <= set(lab.columns)
    assert set(lab["Pneumonia"].dropna()) <= {1.0, 0.0, -1.0}
    assert lab["key"].iloc[0] == "p00001_s1_v1"


def test_key_is_extension_independent():
    assert sub.key_of("train/patient00012/study3/view1_frontal.jpg") == \
        sub.key_of("patient00012/study3/view1_frontal.png")


def _manifest(tmp_path=None):
    meta = _meta()
    lab = sub.parse_label_lines(_labels_lines(meta))
    m = sub.merge_metadata_labels(meta, lab)
    assert len(m) == 300 * 3                               # lateral rows dropped
    sel = sub.assign_patient_splits(sub.select_subset(m, 150, 60, 200, 2, seed=0), seed=0)
    return sub.manifest_frame(sel)


def test_subset_patient_wise_split_and_cap():
    man = _manifest()
    sets = {s: set(man[man.split == s].deid_patient_id) for s in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) \
        and not (sets["val"] & sets["test"])
    assert man.groupby("deid_patient_id").size().max() <= 2
    assert man["split"].notna().all()
    assert set(man.neg_type) >= {"pos", "uncertain", "explicit_neg"}
    assert (man[man.neg_type == "pos"].label == 1).all()
    n = man.deid_patient_id.nunique()
    assert abs(len(sets["train"]) / n - 0.8) < 0.05


@pytest.mark.parametrize("policy", ["zeros", "ones", "drop"])
def test_uncertain_policy_and_eval_drop(policy):
    man = _manifest()
    df = cp.build_splits_table(man, policy, "drop")
    ev = df[df.split.isin(["val", "test"])]
    assert (ev.uncertain == 0).all()                       # evaluation on certain labels only
    tr = df[df.split == "train"]
    if policy == "drop":
        assert (tr.uncertain == 0).all()
    else:
        unc = tr[tr.uncertain == 1]
        assert len(unc) > 0 and (unc.label == (1 if policy == "ones" else 0)).all()
    assert set(df.label) <= {0, 1}
    full = cp.build_splits_table(man, "zeros", "policy")
    assert full.uncertain.sum() > df.uncertain.sum()


def test_history_is_deidentified_and_report_records():
    man = _manifest()
    df = cp.build_splits_table(man)
    assert df["history"].str.contains("XXXX").sum() == 0
    assert (df["history"] != "").any() and (df["history"] == "").any()
    rec = cp.build_report_records(man)
    assert set(rec.pneumonia_label) == {0, 1} and (rec.prob[rec.pneumonia_label == 1] > .6).all()
    assert rec.target.str.startswith("FINDINGS:").all()
    assert (rec.indication == cp.NO_HISTORY).any()
    pos = rec[rec.pneumonia_label == 1]
    assert pos.region.str.contains("right").all() and pos.region.str.contains("lower").all()


def test_save_report_records_and_dataset_real_text(tmp_path):
    man = _manifest()
    stats = cp.save_report_records(cp.build_report_records(man), tmp_path / "rep")
    assert sum(n for n, _ in stats.values()) > 0
    first = json.loads((tmp_path / "rep" / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert {"indication", "prob", "region", "pneumonia_label", "target"} <= set(first)

    df = cp.build_splits_table(man).head(6)
    for r in df["rel_path"]:
        p = tmp_path / r
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), np.full((40, 40), 90, np.uint8))
    ds = ChestXrayDataset(df, root=tmp_path, with_text=True)   # auto -> real history
    assert ds.real_text
    for i in range(len(ds)):
        t = ds[i]["text"]
        assert t == df["history"].iloc[i] or t == "No clinical history provided."
    syn = ChestXrayDataset(df, root=tmp_path, with_text=True, text_source="synthetic")
    assert isinstance(syn[0]["text"], str) and not syn.real_text
    with pytest.raises(ValueError):
        ChestXrayDataset(df.drop(columns="history"), root=tmp_path, text_source="real")


def test_manifest_loader_validates(tmp_path):
    with pytest.raises(FileNotFoundError):
        cp.load_manifest(tmp_path)
    pd.DataFrame({"key": [1]}).to_csv(tmp_path / "manifest.csv", index=False)
    with pytest.raises(ValueError):
        cp.load_manifest(tmp_path)
