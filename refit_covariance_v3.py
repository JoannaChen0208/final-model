"""Covariance-only ML refit for saved Stage 2 V3 models.

Run from the original project root (same directory as evaluate_stage2_v3.py).
No neural-network training, basis estimation, or test outcomes enter optimization.
Requires numpy, scipy, pandas, pyyaml and the original V3 scripts.

Default: all four methods, validation refit only; in a linear DGP the two
parametric labels share the parametric_true fit, exactly as in Stage 2C.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from simulate_dataset_v3 import load_dataset, load_config
from evaluate_stage2_v3 import METHODS, load_model

SPLITS = ("train", "val")
# Same log-Cholesky parameterization as model/covariance.py.
BOUNDS = [(-18., 18.), (None, None), (-18., 18.), (-18., 18.)]


def source_method(method, sc):
    return "parametric_true" if method == "parametric_linear" and sc["basis"] == "linear" else method


def model_folder(root, method, sc, rep):
    return Path(root) / source_method(method, sc) / sc["name"] / f"rep{rep:03d}"


def refit_folder(root, method, sc, rep, split):
    return model_folder(root, method, sc, rep) / split


def encode(D, sigma2):
    L = np.linalg.cholesky(D)
    return np.array([np.log(L[0, 0]), L[1, 0], np.log(L[1, 1]), np.log(sigma2)])


def decode(q):
    a, b, c, s = q
    L = np.array([[np.exp(a), 0.], [b, np.exp(c)]])
    return L @ L.T, float(np.exp(s))


def prepare(data, basis, folder, split):
    """Cache fixed residuals; group equal visit counts for batched exact NLL."""
    if split not in SPLITS:
        raise ValueError("Residual diagnostics only accept train or val")
    x = np.asarray(data[f"{split}/x"])
    n = len(x)
    m = np.asarray(data[f"{split}/m"], int)
    ids = np.asarray(data[f"{split}/obs_subject"], int)
    t = np.asarray(data[f"{split}/obs_t"], float)
    y = np.asarray(data[f"{split}/obs_y"], float)
    f = np.load(Path(folder) / f"{split}_fhat.npy", allow_pickle=False)
    if n == 0 or f.shape != (n, 2) or m.shape != (n,) or np.any(m < 1):
        raise ValueError(f"Invalid subject/coefficient shapes: {folder} {split}")
    if not (len(ids) == len(t) == len(y) == m.sum()):
        raise ValueError("Observation counts disagree")
    if np.any((ids < 0) | (ids >= n)) or not np.array_equal(np.bincount(ids, minlength=n), m):
        raise ValueError("Invalid subject IDs")
    P = basis(t)
    if P.shape != (len(t), 2) or not all(np.isfinite(z).all() for z in (P, t, y, f)):
        raise ValueError("Invalid observations or predictions")
    r = y - np.einsum("ij,ij->i", P, f[ids])
    order = np.lexsort((t, ids))
    groups = np.split(order, np.cumsum(m)[:-1])
    batches = []
    for k in np.unique(m):
        ix = np.stack([groups[i] for i in np.flatnonzero(m == k)])
        batches.append((P[ix], r[ix], np.eye(k)))
    # Verify the refit is later evaluated against the same data and saved coefficients.
    digest = hashlib.sha256()
    for v in (m, ids, t, y, P, f):
        a = np.ascontiguousarray(v)
        digest.update(str((a.shape, a.dtype)).encode())
        digest.update(a.tobytes())
    return batches, n, digest.hexdigest()


def objective(q, batches, n):
    """Mean subject Gaussian NLL (no constant) and analytic gradient.

    d ell / d V = (V^{-1} - V^{-1} r r' V^{-1}) / 2.
    The batched matrices remain subject blocks; no block approximation.
    """
    D, sigma2 = decode(q)
    loss = 0.
    dD = np.zeros((2, 2))
    ds = 0.
    for P, r, I in batches:
        V = P @ D @ P.swapaxes(-1, -2) + sigma2 * I
        C = np.linalg.cholesky(V)
        z = np.linalg.solve(C, r[..., None])
        alpha = np.linalg.solve(C.swapaxes(-1, -2), z)
        inv = np.linalg.solve(C.swapaxes(-1, -2), np.linalg.solve(C, np.broadcast_to(I, V.shape)))
        G = .5 * (inv - alpha @ alpha.swapaxes(-1, -2))
        loss += .5 * np.sum(z*z) + np.log(np.diagonal(C, axis1=-2, axis2=-1)).sum()
        dD += (P.swapaxes(-1, -2) @ G @ P).sum(axis=0)
        ds += np.trace(G, axis1=-2, axis2=-1).sum()
    l00, l11 = np.exp(q[0]), np.exp(q[2])
    L = np.array([[l00, 0.], [q[1], l11]])
    gL = (dD + dD.T) @ L
    grad = np.array([gL[0, 0]*l00, gL[1, 0], gL[1, 1]*l11, ds*sigma2])
    return float(loss/n), grad/n


def projected_gradient(q, grad):
    g = grad.copy()
    for i, (lo, hi) in enumerate(BOUNDS):
        if (lo is not None and q[i] <= lo + 1e-8 and g[i] > 0) or (
                hi is not None and q[i] >= hi - 1e-8 and g[i] < 0):
            g[i] = 0.
    return float(np.max(np.abs(g)))


def optimize_covariance(batches, n, D0, s0, max_iter=1000, gtol=1e-7):
    q0 = encode(D0, s0)
    old, old_grad = objective(q0, batches, n)
    # Second start uses only observed residual scale (never oracle truth).
    scale = max(sum(float(np.sum(r*r)) for _, r, _ in batches) /
                sum(r.size for _, r, _ in batches), 1e-6)
    starts = [q0, encode(np.eye(2)*scale/2, scale/2)]
    candidates, attempts = [], []
    for label, start in zip(("original", "residual_scale"), starts):
        try:
            opt = minimize(objective, start, args=(batches, n), jac=True,
                           method="L-BFGS-B", bounds=BOUNDS,
                           options=dict(maxiter=max_iter, gtol=gtol, ftol=1e-15, maxls=50))
            value, grad = objective(opt.x, batches, n)
            pg = projected_gradient(opt.x, grad)
            # Objective termination alone is insufficient.
            converged = bool(opt.success and np.isfinite(value) and pg <= max(10*gtol, 1e-6))
            record = dict(start=label, optimizer_success=bool(opt.success),
                          converged=converged, status=int(opt.status), message=str(opt.message),
                          iterations=int(opt.nit), function_evaluations=int(opt.nfev),
                          nll=float(value), gradient_inf_norm=float(np.max(np.abs(grad))),
                          projected_gradient_inf_norm=pg)
            attempts.append(record)
            if converged and value <= old + 1e-9:
                candidates.append((value, opt.x.copy(), record))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            attempts.append(dict(start=label, converged=False, message=str(exc)))
    if not candidates:
        raise RuntimeError(f"No converged non-worsening refit: original NLL={old}; attempts={attempts}")
    val, q, best = min(candidates, key=lambda item: item[0])
    # If a non-converged start found a meaningfully better objective, do not silently accept.
    if any(a.get("nll", np.inf) < val - 1e-7 for a in attempts):
        raise RuntimeError(f"A non-converged start found a lower NLL: {attempts}")
    D, s = decode(q)
    eig = np.linalg.eigvalsh(D)
    return D, s, dict(**best, original_nll=old, original_gradient_inf_norm=float(np.max(np.abs(old_grad))),
                      refit_nll=val, nll_improvement=old-val,
                      eigenvalues=eig.tolist(), near_singular=bool(eig[0] <= 1e-7*max(eig[-1], 1.)),
                      log_bound_active=bool(np.any(np.abs(q[[0, 2, 3]]) >= 18-1e-7)),
                      log_cholesky_parameters=q.tolist(), attempts=attempts)


def run(args):
    data, cfg = load_dataset(args.data), load_config(args.dgp_config)
    sc, rep = data["meta/scenario"], int(data["meta/rep"])
    methods = METHODS if args.method == "all" else (args.method,)
    sources = list(dict.fromkeys(source_method(m, sc) for m in methods))
    splits = ("val",)  # Validation-only experiment; training data are never optimized.
    if args.output and (len(sources) != 1 or len(splits) != 1):
        raise ValueError("--output requires exactly one source method and split")
    for source in sources:
        folder = model_folder(args.stage2_root, source, sc, rep)
        basis, _, D0, s0, meta = load_model(folder, source, sc, rep, data, cfg)
        for split in splits:
            batches, n, fingerprint = prepare(data, basis, folder, split)
            old, _ = objective(encode(D0, s0), batches, n)
            np.testing.assert_allclose(old, meta[f"{split}_nll_per_subject"],
                                       rtol=1e-7, atol=1e-8,
                                       err_msg=f"Original NLL mismatch: {folder} {split}")
            D, s, diagnostics = optimize_covariance(batches, n, D0, s0, args.max_iter, args.gtol)
            out = Path(args.output) if args.output else refit_folder(args.refit_root, source, sc, rep, split)
            if out.resolve() == folder.resolve() or (out/"metrics.json").exists():
                raise ValueError(f"Refusing to overwrite existing metrics: {out}")
            out.mkdir(parents=True, exist_ok=True)
            record = dict(stage="covariance_refit_only_v3", scenario=sc["name"], rep=rep,
                          method=source, refit_split=split, n_subjects=n,
                          source_model=str(folder), fit_basis=meta["fit_basis"], data_fingerprint=fingerprint,
                          original_D=D0.tolist(), original_sigma2=float(s0),
                          estimated_D=D.tolist(), estimated_sigma2=s, optimization=diagnostics)
            (out/"metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
            print(f"{source} {split}: NLL {old:.8f} -> {diagnostics['refit_nll']:.8f}; "
                  f"D={D.tolist()}, sigma2={s:.6f}; saved {out}", flush=True)
            if diagnostics["near_singular"] or diagnostics["log_bound_active"]:
                print("WARNING: covariance near singular or log-parameter bound active; inspect diagnostics.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--stage2-root", default="results_v3/stage2")
    p.add_argument("--refit-root", default="results_v3/covariance_refit")
    p.add_argument("--dgp-config", default="config_v3.yaml")
    p.add_argument("--method", choices=("all", *METHODS), default="all")
    p.add_argument("--refit-split", choices=("val",), default="val",
                   help="Validation only (kept for compatibility with earlier commands)")
    p.add_argument("--output", help="Optional override for one method/split only")
    p.add_argument("--max-iter", type=int, default=1000)
    p.add_argument("--gtol", type=float, default=1e-7)
    a = p.parse_args()
    if a.max_iter < 1 or not (0 < a.gtol <= 1e-5):
        p.error("max-iter must be positive; gtol must be in (0,1e-5]")
    run(a)


if __name__ == "__main__":
    main()
