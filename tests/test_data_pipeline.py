import cv2
import numpy as np
import pandas as pd

from pneumoniadx.data.chexpert import assign_splits, build_table
from pneumoniadx.data.preprocess import enhance, load_gray, preprocess
from pneumoniadx.data.symptoms import generate_symptoms
from pneumoniadx.data.text_preprocess import asserted_concepts


def _fake_chexpert(tmp_path, n_patients=400):
    rng = np.random.default_rng(0)
    rows = []
    for p in range(1, n_patients + 1):
        for s in (1, 2):
            pneu = rng.choice([1.0, 0.0, -1.0, np.nan], p=[0.15, 0.45, 0.1, 0.3])
            rows.append({"Path": f"CheXpert-v1.0-small/train/patient{p:05d}/study{s}/view1_frontal.jpg",
                         "Sex": "Male", "Age": 50, "Frontal/Lateral": "Frontal", "AP/PA": "AP",
                         "Pneumonia": pneu})
        rows.append({"Path": f"CheXpert-v1.0-small/train/patient{p:05d}/study1/view2_lateral.jpg",
                     "Sex": "Male", "Age": 50, "Frontal/Lateral": "Lateral", "AP/PA": np.nan,
                     "Pneumonia": 0.0})
    pd.DataFrame(rows).to_csv(tmp_path / "train.csv", index=False)


def test_patient_wise_split_has_no_leakage_and_80_10_10(tmp_path):
    _fake_chexpert(tmp_path)
    df = assign_splits(build_table(tmp_path, "zeros", check_files=False))
    assert not df["rel_path"].str.contains("lateral").any()          # frontal only
    sets = {s: set(df[df.split == s].patient_id) for s in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) \
        and not (sets["val"] & sets["test"])
    n = df.patient_id.nunique()
    assert abs(len(sets["train"]) / n - 0.8) < 0.02
    assert abs(len(sets["val"]) / n - 0.1) < 0.02


import pytest


@pytest.mark.parametrize("layout", ["flat", "kaggle", "stanford_subfolder", "stanford_parent_prefix"])
def test_chexpert_path_layouts(tmp_path, layout):
    """The CSV 'Path' column must resolve for every common way the dataset is unpacked."""
    root = tmp_path / "chexpert"
    csv_dir = root / "CheXpert-v1.0-small" if layout.startswith("stanford") else root
    csv_dir.mkdir(parents=True)
    raw = "CheXpert-v1.0-small/train/patient00001/study1/view1_frontal.jpg"
    pd.DataFrame([{"Path": raw, "Sex": "Male", "Age": 60, "Frontal/Lateral": "Frontal",
                   "AP/PA": "AP", "Pneumonia": 1.0}]).to_csv(csv_dir / "train.csv", index=False)
    img_rel = {"flat": raw,                                           # images under root/CheXpert-v1.0-small/...
               "kaggle": "train/patient00001/study1/view1_frontal.jpg",      # root/train/...
               "stanford_subfolder": "train/patient00001/study1/view1_frontal.jpg",  # root/CheXpert-v1.0-small/train/...
               "stanford_parent_prefix": raw.split("/", 1)[1]}[layout]
    target = (csv_dir / img_rel) if layout != "flat" else (root / img_rel)
    if layout == "stanford_subfolder":
        target = root / "CheXpert-v1.0-small" / img_rel
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), np.full((32, 32), 100, np.uint8))
    df = build_table(root, "zeros")
    assert len(df) == 1 and (root / df["rel_path"].iloc[0]).exists()


def test_uncertain_policies(tmp_path):
    _fake_chexpert(tmp_path)
    z = build_table(tmp_path, "zeros", check_files=False)
    o = build_table(tmp_path, "ones", check_files=False)
    d = build_table(tmp_path, "drop", check_files=False)
    assert o["label"].sum() > z["label"].sum()
    assert len(d) < len(z) and d["uncertain"].sum() == 0


def test_preprocess_shapes_and_range(png_bytes, jpg_bytes):
    for data in (png_bytes, jpg_bytes):
        arr, gray = preprocess(data)
        assert arr.shape == (3, 224, 224) and arr.dtype == np.float32
        assert gray.shape == (224, 224) and gray.dtype == np.uint8


def test_augmentation_changes_image(png_bytes):
    a, _ = preprocess(png_bytes)
    b, _ = preprocess(png_bytes, train=True, rng=np.random.default_rng(1))
    assert not np.allclose(a, b)


def test_bad_image_raises():
    import pytest
    with pytest.raises(ValueError):
        load_gray(b"this is not an image")


def test_dicom_roundtrip(tmp_path):
    pydicom = __import__("pytest").importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    arr = (np.random.default_rng(0).random((64, 64)) * 4000).astype(np.uint16)
    meta = FileMetaDataset(); meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"; meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Rows, ds.Columns = arr.shape; ds.SamplesPerPixel = 1; ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16; ds.BitsStored = 16; ds.HighBit = 15; ds.PixelRepresentation = 0
    ds.PixelData = arr.tobytes()
    p = tmp_path / "x.dcm"; ds.save_as(str(p), write_like_original=False)
    g = load_gray(p)
    assert g.shape == (64, 64) and g.dtype == np.uint8 and g.max() > 200


def test_synthetic_symptoms_are_informative_but_noisy():
    rng = np.random.default_rng(0)
    pos = [generate_symptoms(1, rng, 60, "Male") for _ in range(500)]
    neg = [generate_symptoms(0, rng, 60, "Male") for _ in range(500)]
    has = lambda texts: np.mean([bool(asserted_concepts(t, "symptom") & {"fever", "sputum"}) for t in texts])
    assert has(pos) > 0.6 and has(neg) < 0.35 and has(pos) - has(neg) > 0.3
    assert generate_symptoms(1, np.random.default_rng(5)) == generate_symptoms(1, np.random.default_rng(5))
