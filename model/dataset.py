"""Subject-level sparse longitudinal data loader.

Works with both CSV directory and NPZ file saved by simulate_dataset.py.
No test target, latent truth, random effect, or oracle parameter is exposed
through the training samples.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset, DataLoader
from .basis import basis_matrix


@dataclass
class Subject:
    x: np.ndarray       # (p,)
    times: np.ndarray   # (m_i,)
    y: np.ndarray       # (m_i,)
    psi: np.ndarray     # (m_i, 2)
    subject_id: int


class LongitudinalDataset(Dataset):
    def __init__(self, data: dict, split: str, basis_kind: str, basis_params: dict | None = None):
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val, or test")
        prefix = split + "/"
        x = np.asarray(data[prefix + "x"], dtype=np.float64)
        m = np.asarray(data[prefix + "m"], dtype=np.int64)
        ids = np.asarray(data[prefix + "obs_subject"], dtype=np.int64)
        times = np.asarray(data[prefix + "obs_t"], dtype=np.float64)
        y = np.asarray(data[prefix + "obs_y"], dtype=np.float64)
        if x.ndim != 2 or len(m) != len(x):
            raise ValueError(f"Invalid {split} subject arrays")
        if not (len(ids) == len(times) == len(y) == int(m.sum())):
            raise ValueError(f"Invalid {split} observation arrays")
        if np.any(m < 1) or np.any(ids < 0) or np.any(ids >= len(m)):
            raise ValueError(f"Invalid {split} visit counts or subject indices")
        if not np.array_equal(np.bincount(ids, minlength=len(m)), m):
            raise ValueError(f"{split}: visit counts disagree with subject IDs")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError(f"{split}: non-finite data")
        self.split = split
        self.subjects = []
        for i in range(len(m)):
            mask = ids == i
            ti = times[mask]
            yi = y[mask]
            order = np.argsort(ti, kind="stable")
            ti, yi = ti[order], yi[order]
            self.subjects.append(Subject(x[i], ti, yi, basis_matrix(ti, basis_kind, basis_params), i))

    def __len__(self):
        return len(self.subjects)

    def __getitem__(self, index):
        return self.subjects[index]


def subject_collate(batch: list[Subject]) -> dict:
    """Keep variable-length visits as lists; stack only baseline covariates."""
    import torch
    return {
        "x": torch.as_tensor(np.stack([s.x for s in batch]), dtype=torch.float64),
        "times": [torch.as_tensor(s.times, dtype=torch.float64) for s in batch],
        "y": [torch.as_tensor(s.y, dtype=torch.float64) for s in batch],
        "psi": [torch.as_tensor(s.psi, dtype=torch.float64) for s in batch],
        "subject_id": torch.tensor([s.subject_id for s in batch], dtype=torch.long),
        "m": torch.tensor([len(s.times) for s in batch], dtype=torch.long),
    }


def load_splits(path: str | Path, basis_kind: str, basis_params: dict | None = None):
    """Return (train, val, test) without exposing oracle truth to the model."""
    from simulate_dataset import load_dataset
    data = load_dataset(str(path))
    return tuple(LongitudinalDataset(data, split, basis_kind, basis_params)
                 for split in ("train", "val", "test"))


def make_loader(dataset: LongitudinalDataset, batch_size: int = 32, shuffle: bool = False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=subject_collate)
