"""PyTorch Dataset over the CheXpert split CSV (vision and multimodal)."""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from pneumoniadx.common import config as C
from pneumoniadx.data.preprocess import preprocess
from pneumoniadx.data.symptoms import generate_symptoms


class ChestXrayDataset(Dataset):
    """Returns dict(image=Tensor[3,224,224], label=float, text=str, path=str).

    ``text`` (only when ``with_text=True``) is either
      * ``text_source="real"``: the real clinical-history section of the report
        (CheXpert Plus; column ``history``; empty -> "No clinical history provided."), or
      * ``text_source="synthetic"``: a symptom note generated from the label
        (see ``data/symptoms.py``), deterministic per image.
      * ``text_source="auto"`` (default): real if the table has a ``history`` column.
    """

    def __init__(self, df: pd.DataFrame, root: Path | None = None,
                 train: bool = False, with_text: bool = False, seed: int = C.SEED,
                 text_source: str = "auto"):
        if text_source not in ("auto", "real", "synthetic"):
            raise ValueError("text_source must be auto|real|synthetic")
        if text_source == "real" and "history" not in df.columns:
            raise ValueError("text_source='real' needs a 'history' column (CheXpert Plus table)")
        self.df = df.reset_index(drop=True)
        self.root = Path(root) if root is not None else Path(C.IMAGE_ROOT)
        self.train, self.with_text, self.seed = train, with_text, seed
        self.real_text = text_source == "real" or (text_source == "auto" and "history" in df.columns)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        row = self.df.iloc[i]
        aug_rng = np.random.default_rng() if self.train else None  # random augmentation
        arr, _ = preprocess(self.root / row["rel_path"], train=self.train, rng=aug_rng)
        item = {"image": torch.from_numpy(arr), "label": torch.tensor(float(row["label"])),
                "path": row["rel_path"]}
        if self.with_text and self.real_text:
            h = row.get("history")
            item["text"] = h if isinstance(h, str) and h.strip() else "No clinical history provided."
        elif self.with_text:
            trng = np.random.default_rng((self.seed + zlib.crc32(row["rel_path"].encode())) % (2**32))
            item["text"] = generate_symptoms(int(row["label"]), trng,
                                             age=row.get("age"), sex=row.get("sex"))
        return item


def load_split(split: str, csv: Path = C.CHEXPERT_SPLITS_CSV) -> pd.DataFrame:
    df = pd.read_csv(csv)
    out = df[df["split"] == split]
    if out.empty:
        raise ValueError(f"No rows for split '{split}' in {csv}")
    return out
