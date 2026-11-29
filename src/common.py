"""Shared paths, config loading and small helpers."""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs" / "experiment.yaml"
LABEL_MAP = ROOT / "configs" / "label_map.yaml"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

CATEGORIES = ["DDoS", "DoS", "Recon", "Web", "BruteForce", "Spoofing", "Mirai"]
SPLITS = ["A", "B"]


def load_config(path=CONFIG):
    with open(path) as f:
        return yaml.safe_load(f)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def load_split(split, part):
    """Return (X: float32 ndarray, y: int ndarray (1=attack), category: ndarray of str)."""
    df = pd.read_parquet(PROCESSED / f"split{split}_{part}.parquet")
    feats = feature_names()
    return (
        df[feats].to_numpy(dtype=np.float32),
        df["y"].to_numpy(dtype=np.int8),
        df["category"].to_numpy(dtype=object),
    )


def feature_names():
    return json.loads((PROCESSED / "features.json").read_text())


def benign_train():
    """Benign rows of the training split; identical for split A and B by construction."""
    X, y, _ = load_split("A", "train")
    return X[y == 0]


def append_rows(path, rows, key_cols):
    """Upsert rows (list of dicts) into a CSV keyed by key_cols."""
    path = Path(path)
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        keys = set(map(tuple, new[key_cols].astype(str).to_numpy()))
        mask = [tuple(r) not in keys for r in old[key_cols].astype(str).to_numpy()]
        new = pd.concat([old[mask], new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
