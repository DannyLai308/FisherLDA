"""Dataset loading helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def load_fld(path: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load 2-D Fisher LDA toy data: x1, x2, label."""
    path = path or DATA_DIR / "fld.txt"
    data = np.loadtxt(path, delimiter=",")
    return data[:, :2], data[:, -1].astype(int)


def load_spam(path: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load spam feature matrix (57 attrs) and binary labels."""
    path = path or DATA_DIR / "spam.txt"
    data = np.loadtxt(path, delimiter=",")
    return data[:, :-1], data[:, -1].astype(int)


def make_synthetic_2d(
    n_samples: int = 400,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a clean 2-D binary dataset for demos / stress tests."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=2,
        n_redundant=0,
        n_informative=2,
        n_clusters_per_class=1,
        class_sep=1.4,
        random_state=seed,
    )
    return X, y


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
