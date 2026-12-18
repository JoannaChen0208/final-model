"""Parametric time bases for lmmnnDyn (L=2)."""
from __future__ import annotations
import numpy as np


def basis_matrix(times, kind: str, params: dict | None = None) -> np.ndarray:
    """Return Psi of shape (n_times, 2), with rows [1, h(t)].

    Legacy log and sigmoid bases are endpoint-normalized; plateau and relapse are not. This function does not
    access DGP truth except for the supplied basis family/parameters.
    """
    t = np.asarray(times, dtype=np.float64)
    if t.ndim != 1 or not np.all(np.isfinite(t)):
        raise ValueError("times must be a finite 1-D array")
    if np.any((t < 0) | (t > 1)):
        raise ValueError("times must lie in [0, 1]")
    params = params or {}
    if kind == "linear":
        h = t
    elif kind == "plateau":
        h = -np.expm1(-4.0 * t)
    elif kind == "relapse":
        z = 8.0 * t / 3.0
        h = z * np.exp(1.0 - z)
    elif kind == "log":
        rate = float(params["log_rate"])
        if rate <= -1 or abs(rate) < 1e-12:
            raise ValueError("log_rate must be > -1 and nonzero")
        h = np.log1p(rate * t) / np.log1p(rate)
    elif kind == "sigmoid":
        slope = float(params["sigmoid_slope"])
        center = float(params["sigmoid_center"])
        if slope == 0:
            raise ValueError("sigmoid_slope must be nonzero")
        from scipy.special import expit
        lo, hi = expit(-slope * center), expit(slope * (1 - center))
        if abs(hi - lo) < 1e-12:
            raise ValueError("sigmoid endpoints are numerically indistinguishable")
        h = (expit(slope * (t - center)) - lo) / (hi - lo)
    else:
        raise ValueError(f"Unknown basis kind: {kind}")
    return np.column_stack((np.ones_like(t), h))
