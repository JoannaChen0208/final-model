"""Final model pipeline, end to end, controlled by CONFIG.yaml.

  Stage 1  PACE time basis: fdapace (GCV bandwidths by default) on TRAINING
           observations; basis = orthonormalized [pooled mean, phi1].
  Stage 2  Neural-network fixed effects f(x): joint Gaussian marginal
           likelihood on TRAINING data, early stopping on validation NLL.
  Stage 3  Covariance (D, sigma2): K-fold cross-fitting on the TRAINING subjects.
           Each fold's residuals come from a mean network retrained without that
           fold (same code, settings, basis and validation subjects); exact ML on
           the pooled out-of-fold residuals (multi-start L-BFGS-B). Validation is
           used for early stopping only; predictions use the full-data network.
  Stage 4  Dynamic prediction on TEST subjects: cold start (fixed effect only)
           and warm start (BLUP from visits up to each history cutoff).
  If a dataset carries the latent test trajectories, predictions are scored by
  RMSE against them. Truth never enters fitting.

Usage
  python run_final_model.py                               # everything in CONFIG.yaml
  python run_final_model.py --scenario N500_basis-plateau --rep 0 --rep 1
  python run_final_model.py --data data_v3/N500_basis-plateau/rep000 --workers 1
  python run_final_model.py --overwrite                   # refit even if outputs exist

Outputs (per dataset)  <output_dir>/<scenario>/repXXX/
  basis/      estimated_basis.npz, basis_metrics.json, fdapace_raw/
  network/    checkpoint.pt, history.csv, {train,val,test}_fhat.npy
              crossfit/  train_fhat.npy (out-of-fold), fold_id.npy, folds.json
  metrics.json, prediction_metrics.csv, predictions.npz
  timing.csv  wall-clock and CPU seconds per stage
Summary  <output_dir>/summary/{prediction_metrics.csv, summary_by_scenario.csv, parameters.csv,
                               timing.csv, timing_by_scenario.csv, run_info.json}

Timing: every stage (load, basis, network, covariance, prediction, evaluation)
records wall-clock seconds (time.perf_counter) and CPU seconds (os.times, own
process + child processes, so the R/fdapace call is included). If a PACE basis
is reused from an earlier run, its originally recorded fit time is reported and
flagged basis_cached=True. Data loading is timed separately (load_data) but is
NOT part of the run time: "total" covers basis -> evaluation only, and the run
time of a whole invocation is the sum of the per-dataset totals. With workers > 1, wall-clock times of concurrent
datasets share the machine; CPU times are unaffected.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import yaml


# ------------------------------------------------------------------ config

def load_config(path):
    path = Path(path).resolve()
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = path.parent
    resolve = lambda p: str(p if Path(p).is_absolute() else (base / p).resolve())
    cfg["data"]["root"] = resolve(cfg["data"]["root"])
    cfg["data"]["dgp_config"] = resolve(cfg["data"]["dgp_config"])
    cfg["output_dir"] = resolve(cfg["output_dir"])
    cfg["basis"]["r_script"] = resolve(cfg["basis"]["r_script"])
    if cfg["covariance"]["refit_split"] not in ("crossfit", "val", "train", "none"):
        raise ValueError("covariance.refit_split must be crossfit, val, train or none")
    if cfg["covariance"]["refit_split"] == "crossfit" and int(cfg["covariance"]["n_folds"]) < 2:
        raise ValueError("covariance.n_folds must be at least 2")
    for c in cfg["prediction"]["history_cutoffs"]:
        if not 0 < float(c) < 1:
            raise ValueError("history cutoffs must lie in (0, 1)")
    return cfg


def resolve_reps(spec, scenario, root):
    available = sorted(int(p.name[3:]) for p in (Path(root) / scenario).glob("rep[0-9][0-9][0-9]"))
    if isinstance(spec, dict):
        key = scenario.split("_")[0]
        if key not in spec:
            raise ValueError(f"data.reps has no entry for {key}")
        spec = spec[key]
    if spec == "all":
        reps = available
    elif isinstance(spec, int):
        reps = list(range(spec))
    else:
        reps = [int(r) for r in spec]
    missing = sorted(set(reps) - set(available))
    if missing:
        raise FileNotFoundError(f"{scenario}: missing reps {missing}")
    return reps


def dataset_jobs(cfg, args):
    root = Path(cfg["data"]["root"])
    if args.data:
        p = Path(args.data).resolve()
        return [(p.parent.name, int(p.name[3:]), str(p))]
    scen = cfg["data"]["scenarios"]
    scen = sorted(p.name for p in root.iterdir() if (p / "rep000").exists()) if scen == "all" else list(scen)
    if args.scenario:
        scen = args.scenario
    jobs = []
    for s in scen:
        reps = args.rep if args.rep else resolve_reps(cfg["data"]["reps"], s, root)
        jobs += [(s, r, str(root / s / f"rep{r:03d}")) for r in reps]
    return jobs


# ------------------------------------------------------------------ timing

class StageTimer:
    """Wall-clock and CPU (self + children) seconds for named stages."""

    def __init__(self):
        self.records = {}

    @staticmethod
    def _now():
        t = os.times()
        return time.perf_counter(), t.user + t.system + t.children_user + t.children_system

    def start(self):
        return self._now()

    def stop(self, name, started, **extra):
        w, c = self._now()
        self.records[name] = dict(wall_seconds=w - started[0], cpu_seconds=c - started[1], **extra)
        return self.records[name]


# ------------------------------------------------------------------ stage 1

def interp_basis(grid, psi):
    grid, psi = np.asarray(grid, float), np.asarray(psi, float)

    def basis(t):
        t = np.asarray(t, float)
        if np.any(t < grid[0] - 1e-10) or np.any(t > grid[-1] + 1e-10):
            raise ValueError("Times outside the estimated basis grid")
        t = np.clip(t, grid[0], grid[-1])
        return np.column_stack([np.interp(t, grid, psi[:, j]) for j in range(psi.shape[1])])
    return basis


def stage_basis(data, cfg, out, overwrite):
    """PACE basis from training observations (same construction as Phase A)."""
    from estimate_basis_phase_a_v3 import run_fdapace, orthonormal_columns, subspace_error
    bc = cfg["basis"]
    out.mkdir(parents=True, exist_ok=True)
    npz = out / "estimated_basis.npz"
    if npz.exists() and (out / "basis_metrics.json").exists() and not overwrite:
        with np.load(npz, allow_pickle=False) as z:
            grid, psi = z["grid"].copy(), z["psi"].copy()
        meta = json.loads((out / "basis_metrics.json").read_text())
        meta["cached"] = True
        return interp_basis(grid, psi), grid, psi, meta
    started = StageTimer._now()

    ids = np.asarray(data["train/obs_subject"], int)
    times = np.asarray(data["train/obs_t"], float)
    y = np.asarray(data["train/obs_y"], float)
    if np.any((times < 0) | (times > 1)) or not np.isfinite(y).all():
        raise ValueError("Training times must lie in [0, 1] and outcomes must be finite")
    G = int(bc["grid_size"])
    grid = np.linspace(0.0, 1.0, G)
    w = np.full(G, 1.0 / (G - 1))
    w[[0, -1]] *= 0.5
    ns = SimpleNamespace(rscript=bc["rscript"], r_script=bc["r_script"], grid_size=G,
                         mean_bw_method=bc["mean_bw_method"], cov_bw_method=bc["cov_bw_method"],
                         max_extrapolation=float(bc["max_extrapolation"]))
    mu, Gcov, phi, eig, mean_bw, cov_bw, extra = run_fdapace(ids, times, y, grid, ns, out)
    psi = orthonormal_columns(np.column_stack((mu, phi[:, 0])), w, tol=float(bc["rank_tol"]))
    if psi is None:
        raise RuntimeError("PACE basis: pooled mean and phi1 are (nearly) collinear")
    for j in range(2):  # sign convention for reproducibility
        if psi[int(np.argmax(np.abs(psi[:, j]))), j] < 0:
            psi[:, j] *= -1
    cosine = abs(np.dot(w, mu * phi[:, 0])) / np.sqrt(np.dot(w, mu ** 2) * np.dot(w, phi[:, 0] ** 2))
    meta = dict(mean_bw_method=bc["mean_bw_method"], cov_bw_method=bc["cov_bw_method"],
                mean_bandwidth=mean_bw, cov_bandwidth=cov_bw,
                mean_phi1_angle_degrees=float(np.degrees(np.arccos(np.clip(cosine, 0, 1)))),
                leading_eigenvalues=eig[:5].tolist(), **extra)
    if "truth/D" in data:  # evaluation only
        from simulate_dataset_v3 import load_config as load_dgp, true_basis
        from estimate_basis_phase_a_v3 import orthonormal_columns as orth
        Pt = true_basis(data["meta/scenario"], load_dgp(cfg["data"]["dgp_config"]), grid)
        meta["basis_subspace_frobenius_error"] = subspace_error(orth(Pt, w), psi, w)
    np.savez_compressed(npz, grid=grid, psi=psi, pooled_mean=mu, covariance=Gcov,
                        eigenvalues=eig, phi1=phi[:, 0])
    w1, c1 = StageTimer._now()
    meta["fit_wall_seconds"], meta["fit_cpu_seconds"] = w1 - started[0], c1 - started[1]
    (out / "basis_metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta["cached"] = False
    return interp_basis(grid, psi), grid, psi, meta


# ------------------------------------------------------------------ stage 2

def fit_network(data, basis, cfg, seed):
    """Train the mean network (jointly with D, sigma2) on data["train/*"], early stopping on data["val/*"].

    Returns (predict, D, sigma2, info, history, checkpoint); predict maps raw x to coefficients f(x).
    """
    import torch
    from model.network import FixedEffectNet, y_scale, scaled_y, decay_groups
    from model.covariance import LearnableCovariance
    from model.likelihood import joint_nll
    from model.dataset import make_loader
    from estimated_basis_phase_b import EstimatedLongitudinalDataset

    tc, nc = cfg["training"], cfg["network"]
    torch.set_num_threads(int(tc["torch_num_threads"]))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.float64)
    adapter = SimpleNamespace(evaluate=basis)
    # Fit on y / ys (training SD, no centering); f x ys and (D, sigma2) x ys^2 are returned.
    ys = y_scale(data)
    train, val = (EstimatedLongitudinalDataset(scaled_y(data, ys), s, adapter) for s in ("train", "val"))

    xtr = np.asarray(data["train/x"], float)
    p = xtr.shape[1]
    if nc.get("standardize_x", True):
        xmean, xstd = xtr.mean(0), xtr.std(0)
    else:
        xmean, xstd = np.zeros(p), np.ones(p)
    xstd = np.where(xstd < 1e-10, 1.0, xstd)
    mean, scale = torch.as_tensor(xmean), torch.as_tensor(xstd)

    model = FixedEffectNet(p=p, output_dim=2, hidden_dims=tuple(nc["hidden_dims"]),
                           dropout=float(nc["dropout"])).double()
    cov = LearnableCovariance(init_D_diag=float(tc["init_D_diag"]),
                              init_sigma2=float(tc["init_sigma2"])).double()
    opt = torch.optim.AdamW(
        [dict(g, lr=float(tc["learning_rate"])) for g in decay_groups(model, tc["weight_decay"])]  # biases: no decay
        + [{"params": cov.parameters(), "lr": float(tc["covariance_learning_rate"]), "weight_decay": 0.0}])
    bs = int(tc["batch_size"])
    train_loader = make_loader(train, bs, shuffle=True)
    train_eval, val_loader = make_loader(train, bs), make_loader(val, bs)

    def nll(loader):
        model.eval()
        cov.eval()
        tot = cnt = 0
        with torch.no_grad():
            for b in loader:
                l, n = joint_nll(b, model((b["x"] - mean) / scale), cov)
                tot, cnt = tot + l.item(), cnt + n
        return tot / cnt

    snap = lambda m: {k: v.detach().clone() for k, v in m.state_dict().items()}
    best, best_epoch, bad, history = float("inf"), -1, 0, []
    for epoch in range(1, int(tc["epochs"]) + 1):
        model.train()
        cov.train()
        for b in train_loader:
            l, n = joint_nll(b, model((b["x"] - mean) / scale), cov)
            loss = l / n
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        tr_nll, va_nll = nll(train_eval), nll(val_loader)
        with torch.no_grad():
            D, s2 = cov()
        history.append(dict(epoch=epoch, train_nll_per_subject=tr_nll, val_nll_per_subject=va_nll,
                            D00=D[0, 0].item(), D01=D[0, 1].item(), D11=D[1, 1].item(), sigma2=s2.item()))
        if np.isfinite(va_nll) and va_nll < best - 1e-8:
            best, best_epoch, bad = va_nll, epoch, 0
            best_model, best_cov = snap(model), snap(cov)
        else:
            bad += 1
        if bad >= int(tc["patience"]):
            break
    if best_epoch < 0:
        raise RuntimeError("No finite validation loss")
    model.load_state_dict(best_model)
    cov.load_state_dict(best_cov)
    model.eval()
    with torch.no_grad():
        D, s2 = cov()

    def predict(x):
        with torch.no_grad():
            return model((torch.as_tensor(np.asarray(x, float)) - mean) / scale).numpy() * ys
    D, s2 = D * ys ** 2, s2 * ys ** 2
    info = dict(best_epoch=best_epoch, epochs_run=len(history), joint_val_nll_per_subject=best, y_scale=ys,
                joint_train_nll_per_subject=history[best_epoch - 1]["train_nll_per_subject"])
    checkpoint = dict(model_state=best_model, covariance_state=best_cov, input_mean=mean,
                      input_std=scale, network_config=nc, training_config=tc, best_epoch=best_epoch,
                      y_scale=ys)  # network outputs x y_scale = f(x); history D / sigma2 are on the y / y_scale scale
    return predict, D.numpy().copy(), float(s2.item()), info, history, checkpoint


def stage_network(data, basis, cfg, seed, out):
    import torch
    predict, D, s2, info, history, checkpoint = fit_network(data, basis, cfg, seed)
    fhat = {s: predict(data[f"{s}/x"]) for s in ("train", "val", "test")}
    out.mkdir(parents=True, exist_ok=True)
    for s, f in fhat.items():
        np.save(out / f"{s}_fhat.npy", f)
    with open(out / "history.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(history[0]))
        wr.writeheader()
        wr.writerows(history)
    torch.save(checkpoint, out / "checkpoint.pt")
    return fhat, D, s2, info


# ------------------------------------------------------------------ stage 3

def train_subset(data, keep):
    """Data dict whose training split holds only subjects `keep` (renumbered 0..); validation unchanged."""
    ids = np.asarray(data["train/obs_subject"], int)
    new_id = np.full(len(data["train/x"]), -1)
    new_id[keep] = np.arange(len(keep))
    rows = new_id[ids] >= 0
    sub = {k: v for k, v in data.items() if k.startswith("val/")}
    sub.update({"train/x": np.asarray(data["train/x"])[keep], "train/m": np.asarray(data["train/m"])[keep],
                "train/obs_subject": new_id[ids[rows]],
                "train/obs_t": np.asarray(data["train/obs_t"])[rows],
                "train/obs_y": np.asarray(data["train/obs_y"])[rows]})
    return sub


def assign_folds(n, k, seed):
    """Random fold number 0..k-1 for each of n training subjects; sizes differ by at most one."""
    if n < k:
        raise ValueError(f"{n} training subjects cannot be split into {k} folds")
    return np.random.default_rng([seed, k]).permutation(n) % k


def crossfit_means(data, basis, cfg, seed, out):
    """Out-of-fold f(x) for every training subject, saved as <out>/train_fhat.npy.

    Each fold repeats fit_network with the same settings, seed, basis and validation
    subjects, on the other folds only. The fold's own D and sigma2 are discarded.
    """
    n, k = len(data["train/x"]), int(cfg["covariance"]["n_folds"])
    fold_id = assign_folds(n, k, seed)
    fhat, folds = np.full((n, 2), np.nan), []
    for j in range(k):
        held = np.flatnonzero(fold_id == j)
        predict, _, _, info, _, _ = fit_network(train_subset(data, np.flatnonzero(fold_id != j)), basis, cfg, seed)
        fhat[held] = predict(np.asarray(data["train/x"])[held])
        folds.append(dict(fold=j, n_fit=n - len(held), n_held_out=len(held), **info))
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "train_fhat.npy", fhat)
    np.save(out / "fold_id.npy", fold_id)
    (out / "folds.json").write_text(json.dumps(folds, indent=2), encoding="utf-8")
    return folds


def stage_covariance(data, basis, D0, s0, cfg, seed, out):
    from refit_covariance_v3 import prepare, optimize_covariance
    split, folds = cfg["covariance"]["refit_split"], None
    if split == "none":
        return D0, s0, None
    if split == "crossfit":
        folds = crossfit_means(data, basis, cfg, seed, out / "crossfit")
        batches, n, fingerprint = prepare(data, basis, out / "crossfit", "train")  # out-of-fold residuals
    else:
        batches, n, fingerprint = prepare(data, basis, out, split)  # reads <out>/<split>_fhat.npy
    D, s2, diag = optimize_covariance(batches, n, D0, s0, int(cfg["covariance"]["max_iter"]),
                                      float(cfg["covariance"]["gtol"]))
    diag["data_fingerprint"] = fingerprint
    diag["refit_split"] = split
    if folds is not None:
        diag["folds"] = folds
    return D, s2, diag


# ------------------------------------------------------------------ stage 4

def dynamic_predict(data, basis, fixed, D, s2, cfg):
    """Cold / warm-start latent-trajectory predictions on the test split."""
    from evaluate_dynamic_prediction_v3 import posterior_mean
    pc = cfg["prediction"]
    n = len(data["test/x"])
    targets = np.asarray(data["test/targets"], float)
    ids = np.asarray(data["test/obs_subject"], int)
    times = np.asarray(data["test/obs_t"], float)
    y = np.asarray(data["test/obs_y"], float)
    order = np.argsort(ids, kind="stable")
    groups = np.split(order, np.cumsum(np.bincount(ids, minlength=n))[:-1])
    Pobs, Pt = basis(times), basis(targets)
    settings = ([("cold", None)] if pc["cold"] else []) + [
        (f"warm_{int(round(float(c) * 100)):03d}", float(c)) for c in pc["history_cutoffs"]]
    out = {}
    for name, cutoff in settings:
        mask = np.ones(len(targets), bool) if cutoff is None else targets > cutoff
        pred = fixed @ Pt[mask].T
        counts = np.zeros(n, int)
        if cutoff is not None:
            for i, ix in enumerate(groups):
                ix = ix[times[ix] <= cutoff]
                counts[i] = len(ix)
                pred[i] += Pt[mask] @ posterior_mean(fixed[i], D, s2, Pobs[ix], y[ix])
        out[name] = dict(prediction=pred, targets=targets[mask], history_counts=counts)
    return out


def score(pred, truth):
    """RMSE of predicted vs test targets over all (subject, target) pairs with a finite target.

    Simulation: targets are the latent trajectories (all finite). Real data: targets are the
    observed test outcomes, NaN where a subject has no visit, so only observed pairs count."""
    rows = []
    for name, r in pred.items():
        mask = np.isin(truth["targets"], r["targets"])
        row = dict(setting=name, n_targets=len(r["targets"]), mean_history=float(r["history_counts"].mean()),
                   n_zero_history=int((r["history_counts"] == 0).sum()))
        if truth.get("X") is not None:
            X = truth["X"][:, mask]
            ok = np.isfinite(X)
            row["n_pairs"] = int(ok.sum())
            if ok.any():
                row["rmse"] = float(np.sqrt(np.mean((r["prediction"][ok] - X[ok]) ** 2)))
        rows.append(row)
    return rows


# ------------------------------------------------------------------ one dataset

def warn_stale(out, used, want):
    """Existing results are reused as they are; say so if their (D, sigma2) came from another method."""
    if used != want:
        print(f"WARNING: {out} reused, but its covariance used {used}, CONFIG asks for {want}. "
              "Use --overwrite or another output_dir.", flush=True)


def run_dataset(job):
    scenario, rep, path, cfg, overwrite = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from simulate_dataset_v3 import load_dataset, load_config as load_dgp, true_basis
    out = Path(cfg["output_dir"]) / scenario / f"rep{rep:03d}"
    if (out / "metrics.json").exists() and not overwrite:
        old = json.loads((out / "metrics.json").read_text())
        warn_stale(out, (old.get("covariance_refit") or {}).get("refit_split", "none"),
                   cfg["covariance"]["refit_split"])
        return old
    timer = StageTimer()
    t = timer.start()
    data = load_dataset(path)
    timer.stop("load_data", t, excluded_from_total=True)
    t_all = timer.start()  # run time starts after the data are loaded
    seed = int(cfg["training"]["seed"]) + rep

    t = timer.start()
    basis, grid, psi, basis_meta = stage_basis(data, cfg, out / "basis", overwrite)
    if basis_meta.get("cached") and "fit_wall_seconds" in basis_meta:
        timer.records["basis"] = dict(wall_seconds=basis_meta["fit_wall_seconds"],
                                      cpu_seconds=basis_meta["fit_cpu_seconds"], cached=True)
    else:
        timer.stop("basis", t, cached=bool(basis_meta.get("cached")))
    t = timer.start()
    fhat, Dj, sj, train_meta = stage_network(data, basis, cfg, seed, out / "network")
    timer.stop("network", t, epochs_run=train_meta["epochs_run"])
    t = timer.start()
    D, s2, cov_diag = stage_covariance(data, basis, Dj, sj, cfg, seed, out / "network")
    timer.stop("covariance", t)
    t = timer.start()
    pred = dynamic_predict(data, basis, fhat["test"], D, s2, cfg)
    timer.stop("prediction", t, n_test=len(data["test/x"]))
    t = timer.start()

    has_truth = "test/X_target" in data
    truth = dict(targets=np.asarray(data["test/targets"], float),
                 X=np.asarray(data["test/X_target"], float) if has_truth else None)
    rows = score(pred, truth)
    timer.stop("evaluation", t)

    metrics = dict(scenario=scenario, rep=rep, data=path, seed=seed,
                   n_train=len(data["train/x"]), n_val=len(data["val/x"]), n_test=len(data["test/x"]),
                   basis=basis_meta, training=train_meta,
                   joint_D=Dj.tolist(), joint_sigma2=sj,
                   estimated_D=np.asarray(D).tolist(), estimated_sigma2=float(s2),
                   covariance_refit=cov_diag, prediction=rows)
    if "truth/D" in data:  # D in DGP coordinates via least-squares alignment (evaluation only)
        sc, dgp = data["meta/scenario"], load_dgp(cfg["data"]["dgp_config"])
        w = np.ones(len(grid))
        w[[0, -1]] = 0.5
        Pt = true_basis(sc, dgp, grid)
        B = np.linalg.lstsq(np.sqrt(w)[:, None] * Pt, np.sqrt(w)[:, None] * psi, rcond=None)[0]
        Dtrue = np.asarray(data["truth/D"], float)
        metrics.update(true_D=Dtrue.tolist(), true_sigma2=float(data["truth/sigma2"]),
                       aligned_D=(B @ D @ B.T).tolist(),
                       random_effect_kernel_rmse=float(np.sqrt(np.mean((psi @ D @ psi.T - Pt @ Dtrue @ Pt.T) ** 2))),
                       test_fixed_trajectory_rmse=float(np.sqrt(np.mean(
                           (fhat["test"] @ psi.T - np.asarray(data["test/f0"]) @ Pt.T) ** 2))))
    out.mkdir(parents=True, exist_ok=True)
    if cfg["prediction"]["save_predictions"]:
        np.savez_compressed(out / "predictions.npz", **{f"{k}__{f}": v[f] for k, v in pred.items()
                                                         for f in ("prediction", "targets", "history_counts")})
    with open(out / "prediction_metrics.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    timer.stop("total", t_all)
    if timer.records["basis"].get("cached"):  # total should reflect the full pipeline cost
        timer.records["total"]["wall_seconds"] += timer.records["basis"]["wall_seconds"]
        timer.records["total"]["cpu_seconds"] += timer.records["basis"]["cpu_seconds"]
    metrics["timing"] = timer.records
    metrics["basis_cached"] = bool(timer.records["basis"].get("cached"))
    with open(out / "timing.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["stage", "wall_seconds", "cpu_seconds"])
        for k, v in timer.records.items():
            wr.writerow([k, f"{v['wall_seconds']:.4f}", f"{v['cpu_seconds']:.4f}"])
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    msg = " ".join(f"{r['setting']}={r.get('rmse', float('nan')):.4f}" for r in rows)
    print(f"[done] {scenario} rep{rep:03d}  epoch={train_meta['best_epoch']}  "
          f"sigma2={s2:.3f}  rmse: {msg}  "
          f"(total {timer.records['total']['wall_seconds']:.1f}s: basis {timer.records['basis']['wall_seconds']:.1f}, "
          f"network {timer.records['network']['wall_seconds']:.1f})", flush=True)
    return metrics


# ------------------------------------------------------------------ summary

STAGES = ("load_data", "basis", "network", "covariance", "prediction", "evaluation", "total")


def summarize(results, cfg, run_info=None):
    import pandas as pd
    out = Path(cfg["output_dir"]) / "summary"
    out.mkdir(parents=True, exist_ok=True)
    rows, params = [], []
    for m in results:
        for r in m["prediction"]:
            rows.append(dict(scenario=m["scenario"], rep=m["rep"], **r))
        D = m.get("aligned_D", m["estimated_D"])
        params.append(dict(scenario=m["scenario"], rep=m["rep"], best_epoch=m["training"]["best_epoch"],
                           D00=D[0][0], D01=D[0][1], D11=D[1][1], sigma2=m["estimated_sigma2"],
                           kernel_rmse=m.get("random_effect_kernel_rmse"),
                           f0_traj_rmse=m.get("test_fixed_trajectory_rmse")))
    pm, pa = pd.DataFrame(rows), pd.DataFrame(params)
    pm.to_csv(out / "prediction_metrics.csv", index=False)
    pa.to_csv(out / "parameters.csv", index=False)
    value = "rmse"
    g = pm.groupby(["scenario", "setting"])[value]
    summ = pd.DataFrame({"n_reps": g.size(), f"{value}_mean": g.mean(),
                         f"{value}_mc_se": g.std(ddof=1) / np.sqrt(g.size())}).reset_index()
    summ.to_csv(out / "summary_by_scenario.csv", index=False)
    trows = []
    for m in results:
        if "timing" not in m:
            continue
        row = dict(scenario=m["scenario"], rep=m["rep"], basis_cached=m.get("basis_cached", False))
        for st in STAGES:
            row[f"{st}_wall_s"] = m["timing"][st]["wall_seconds"]
            row[f"{st}_cpu_s"] = m["timing"][st]["cpu_seconds"]
        row["epochs_run"] = m["training"]["epochs_run"]
        trows.append(row)
    if trows:
        tm = pd.DataFrame(trows)
        tm.to_csv(out / "timing.csv", index=False)
        cols = [c for c in tm.columns if c.endswith("_s")] + ["epochs_run"]
        tg = tm.groupby("scenario")[cols]
        tsum = tg.mean().add_suffix("_mean").join(tg.std(ddof=1).add_suffix("_sd"))
        tsum.insert(0, "n_reps", tm.groupby("scenario").size())
        tsum.reset_index().to_csv(out / "timing_by_scenario.csv", index=False)
    if run_info is not None:
        (out / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    pg = pa.groupby("scenario")[["D00", "D01", "D11", "sigma2", "kernel_rmse", "f0_traj_rmse"]].mean()
    print("\n" + value.upper() + " (mean over reps)")
    print(summ.pivot(index="scenario", columns="setting", values=f"{value}_mean").round(4).to_string())
    print("\nCOVARIANCE (mean over reps; D in DGP coordinates when truth is available)")
    print(pg.round(3).to_string())
    if trows:
        show = [f"{st}_wall_s" for st in STAGES]
        print("\nRUNTIME, wall-clock seconds per dataset (mean over reps; total excludes load_data)")
        print(tm.groupby("scenario")[show].mean().rename(columns=lambda c: c[:-7]).round(2).to_string())
        print("CPU seconds per dataset, total (mean): " + ", ".join(
            f"{k}={v:.1f}" for k, v in tm.groupby("scenario")["total_cpu_s"].mean().items()))
    if run_info is not None:
        print(f"Whole run: {run_info['run_wall_seconds']:.1f}s wall-clock / {run_info['run_cpu_seconds']:.1f}s CPU "
              f"(sum of per-dataset totals, data loading excluded); {run_info['n_datasets']} dataset(s), "
              f"{run_info['workers']} worker(s). Elapsed incl. loading and process start-up: "
              f"{run_info['elapsed_wall_seconds_incl_loading']:.1f}s")
    print(f"\nSummary saved to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "CONFIG.yaml"))
    ap.add_argument("--data", help="run a single dataset folder (overrides data.scenarios / data.reps)")
    ap.add_argument("--scenario", action="append", help="restrict to scenario(s); repeatable")
    ap.add_argument("--rep", action="append", type=int, help="restrict to rep(s); repeatable")
    ap.add_argument("--workers", type=int, help="override config workers")
    ap.add_argument("--overwrite", action="store_true", help="refit even if outputs exist")
    args = ap.parse_args()
    cfg = load_config(args.config)
    overwrite = args.overwrite or bool(cfg.get("overwrite", False))
    workers = args.workers or int(cfg.get("workers", 1))
    jobs = [(s, r, p, cfg, overwrite) for s, r, p in dataset_jobs(cfg, args)]
    print(f"Final model: {len(jobs)} dataset(s), {workers} worker(s), output -> {cfg['output_dir']}", flush=True)
    t_run = time.perf_counter()
    if workers > 1 and len(jobs) > 1:
        with get_context("spawn").Pool(workers) as pool:
            results = pool.map(run_dataset, jobs, chunksize=1)
    else:
        results = [run_dataset(j) for j in jobs]
    import platform
    tot = [m["timing"]["total"] for m in results if "timing" in m]
    run_info = dict(run_wall_seconds=float(sum(t["wall_seconds"] for t in tot)),
                    run_cpu_seconds=float(sum(t["cpu_seconds"] for t in tot)),
                    data_loading_excluded=True,
                    elapsed_wall_seconds_incl_loading=time.perf_counter() - t_run,
                    n_datasets=len(jobs), workers=workers,
                    cpu_count=os.cpu_count(),
                    platform=platform.platform(), python=platform.python_version(),
                    torch_num_threads=int(cfg["training"]["torch_num_threads"]),
                    finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    summarize(results, cfg, run_info)


if __name__ == "__main__":
    main()
