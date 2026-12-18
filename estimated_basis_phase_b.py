"""Load a fixed Phase A time basis and evaluate it by interpolation."""
from pathlib import Path
import numpy as np
from model.dataset import LongitudinalDataset

class EstimatedBasis:
    def __init__(self, path):
        self.path = str(Path(path).resolve())
        with np.load(path, allow_pickle=False) as z:
            self.grid = np.asarray(z['grid'], dtype=np.float64)
            self.psi = np.asarray(z['psi'], dtype=np.float64)
        if self.grid.ndim != 1 or len(self.grid) < 2 or self.psi.shape != (len(self.grid), 2):
            raise ValueError('Expected grid (G,) and psi (G,2)')
        if not np.isfinite(self.grid).all() or not np.isfinite(self.psi).all() or not np.all(np.diff(self.grid)>0):
            raise ValueError('Invalid estimated basis grid/values')

    def evaluate(self, times):
        t = np.asarray(times, dtype=np.float64)
        if not np.isfinite(t).all():
            raise ValueError('Nonfinite times')
        if np.any(t < self.grid[0]-1e-10) or np.any(t > self.grid[-1]+1e-10):
            raise ValueError('Prediction times outside estimated basis grid')
        t = np.clip(t, self.grid[0], self.grid[-1])
        return np.column_stack([np.interp(t, self.grid, self.psi[:,j]) for j in range(2)])

class EstimatedLongitudinalDataset(LongitudinalDataset):
    def __init__(self, data, split, estimated_basis):
        # Base loader validates and groups subjects; temporary linear psi is overwritten.
        super().__init__(data, split, 'linear', {})
        for subject in self.subjects:
            subject.psi = estimated_basis.evaluate(subject.times)
