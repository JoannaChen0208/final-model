"""Compare candidate models on the same datasets: prediction, estimation, time.

Candidates (CONFIG.yaml -> comparison.models)
  lmm    Linear mixed model, lme4 (R):  y ~ (x1..xp) * t + (1 + t | subject), ML on training.
  nn     Neural network ignoring random effects: inputs (x, t) -> y, MSE, early stopping
         on validation MSE. No BLUP update: warm settings are matched horizons only.
  lmmnn  LMMNN (dynamic LMMNN backend, TensorFlow): NN(x, t) fixed part + random
         intercept/slope in [1, t]; D, sigma2 by ML on cross-fitted training residuals
         (same folds as ours; comparison.lmmnn.covariance: original keeps the joint estimate).
  lstm   Recurrent baseline (train_lstm_v3.py, model/lstm.py; GRU cell, name kept): MLP(x) sets
         the initial state, one GRU layer reads the visit history (t, y, dt), a decoder MLP maps (state, x-embedding,
         tau) -> y(tau). Cold = empty history, warm = history t <= cutoff. No random
         effects (no Z, D, sigma2).
  ours   Final model: PACE(GCV) basis -> NN fixed effects -> D, sigma2 by ML on
         cross-fitted training residuals (run_final_model.py, identical code path).

Every model is reduced to the same objects -- test fixed-effect mean at the
target times and at the observed visit times, a random-effect design Z(t), and
(D, sigma2) -- so cold/warm dynamic prediction and its RMSE against the
latent test trajectories use one shared implementation.

Prediction  RMSE of the predicted vs latent test trajectories, per setting.

Estimation (simulation truth, evaluation only)
  f0_traj_rmse    population-mean trajectory on the truth grid vs f0(x) Psi_true(t)
  kernel_rmse     random-effect covariance kernel Z D Z' vs Psi_true D Psi_true'
  D_proj_error    ||D_hat - A D A'||_F, truth projected into the model's Z space
  sigma2_abs_error
Time (data loading excluded): fit seconds (all estimation steps) and predict
seconds (test fixed effects + BLUP updates), wall-clock and CPU.

Usage
  python run_comparison.py                                  # all models, CONFIG.yaml datasets
  python run_comparison.py --models lmm ours --scenario N500_basis-plateau --rep 0
  python run_comparison.py --models lmmnn ours --output-dir results_compare_crossfit
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np

from run_final_model import (load_config, dataset_jobs, stage_basis, stage_network,
                             stage_covariance, score, warn_stale,
                             assign_folds, train_subset)

MODELS = ("lmm", "nn", "lmmnn", "lstm", "ours")
LABELS = {"lmm": "LMM (lme4)", "nn": "Neural network", "lmmnn": "LMMNN", "lstm": "LSTM", "ours": "Ours"}


# ------------------------------------------------------------------ config

def load_comparison_config(path):
    cfg = load_config(path)
    cc = cfg.get("comparison")
    if cc is None:
        raise ValueError("CONFIG has no 'comparison' section")
    base = Path(path).resolve().parent
    res = lambda p: str(p if Path(p).is_absolute() else (base / p).resolve())
    cc["output_dir"] = res(cc["output_dir"])
    cc["lmm"]["r_script"] = res(cc["lmm"]["r_script"])
    cc["lmm"]["lmm_functions"] = res(cc["lmm"]["lmm_functions"])
    cc["lmmnn"]["backend_dir"] = res(cc["lmmnn"]["backend_dir"])
    if cc["lmmnn"]["covariance"] not in ("crossfit", "refit_val", "original"):
        raise ValueError("comparison.lmmnn.covariance must be crossfit, refit_val or original")
    if cc["lmmnn"]["covariance"] == "crossfit" and int(cfg["covariance"]["n_folds"]) < 2:
        raise ValueError("covariance.n_folds must be at least 2")
    unknown = set(cc["models"]) - set(MODELS)
    if unknown:
        raise ValueError(f"Unknown models {unknown}; choose from {MODELS}")
    return cfg


def merged(cfg, name):
    """Network/training settings of a baseline: CONFIG network/training, overridden by comparison.<name>."""
    net, tr = copy.deepcopy(cfg["network"]), copy.deepcopy(cfg["training"])
    for k, v in (cfg["comparison"].get(name) or {}).items():
        if k in net:
            net[k] = v
        elif k in tr:
            tr[k] = v
    return net, tr


# ------------------------------------------------------------------ tuned hyperparameters
# The network models (nn, lmmnn, lstm, ours) get the same grid (comparison.tuning.grid), each
# selected on its own validation criterion only (tune_hyperparams.py). run_dataset applies the
# selection of the dataset's scenario before fitting.

TUNED_MODELS = ("nn", "lmmnn", "lstm", "ours")


def tuning_dir(cfg):
    return Path(cfg["comparison"]["output_dir"]) / "tuning"


def with_hparams(cfg, model, hp):
    """Copy of cfg where `model` uses hyperparameters hp (learning_rate / weight_decay / dropout)."""
    cfg = copy.deepcopy(cfg)
    if not hp:
        return cfg
    if model == "ours":  # the proposed model reads `training` / `network` directly
        for k, v in hp.items():
            (cfg["network"] if k in cfg["network"] else cfg["training"])[k] = v
    else:  # nn / lmmnn via merged(), lstm via comparison.lstm
        cfg["comparison"][model] = dict(cfg["comparison"].get(model) or {}, **hp)
    return cfg


def load_tuned(cfg):
    """{scenario: {model: hp}} from tune_hyperparams.py, or None when tuning is switched off."""
    tc = cfg["comparison"].get("tuning")
    if not tc or not tc.get("use", True):
        return None
    f = tuning_dir(cfg) / "selected.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: run tune_hyperparams.py first (same --config / "
                                "--output-dir), or set comparison.tuning.use: false")
    return {sc: {m: r["hparams"] for m, r in ms.items()} for sc, ms in json.loads(f.read_text()).items()}


def cpu_seconds():
    t = os.times()
    return t.user + t.system + t.children_user + t.children_system


# ------------------------------------------------------------------ shared prediction

def dynamic_from_fixed(data, out, cfg):
    """Cold / warm prediction from model-specific fixed means and (Z, D, sigma2)."""
    pc = cfg["prediction"]
    targets = np.asarray(data["test/targets"], float)
    ids = np.asarray(data["test/obs_subject"], int)
    times = np.asarray(data["test/obs_t"], float)
    y = np.asarray(data["test/obs_y"], float)
    n = len(data["test/x"])
    groups = np.split(np.argsort(ids, kind="stable"), np.cumsum(np.bincount(ids, minlength=n))[:-1])
    F, fobs, Z, D, s2 = out["fixed_target"], out["fixed_obs"], out["Z"], out["D"], out["sigma2"]
    if F.shape != (n, len(targets)) or fobs.shape != y.shape:
        raise ValueError("Fixed-effect predictions have unexpected shapes")
    resid = y - fobs
    settings = ([("cold", None)] if pc["cold"] else []) + [
        (f"warm_{int(round(float(c) * 100)):03d}", float(c)) for c in pc["history_cutoffs"]]
    res = {}
    for name, cutoff in settings:
        mask = np.ones(len(targets), bool) if cutoff is None else targets > cutoff
        pred = F[:, mask].copy()
        counts = np.zeros(n, int)
        if cutoff is not None:
            Zt = Z(targets[mask]) if D is not None else None
            for i, ix in enumerate(groups):
                ix = ix[times[ix] <= cutoff]
                counts[i] = len(ix)
                if D is None or not len(ix):
                    continue  # nn: no random effects, prediction is not updated
                Zh = Z(times[ix])
                V = Zh @ D @ Zh.T + s2 * np.eye(len(ix))
                pred[i] += Zt @ (D @ Zh.T @ np.linalg.solve(V, resid[ix]))
        res[name] = dict(prediction=pred, targets=targets[mask], history_counts=counts)
    return res


def estimation_metrics(data, cfg, grid, fixed_grid, Z, D, s2):
    from simulate_dataset_v3 import load_config as load_dgp, true_basis
    if "truth/D" not in data:
        return {}
    Pt = true_basis(data["meta/scenario"], load_dgp(cfg["data"]["dgp_config"]), grid)
    Dt, st = np.asarray(data["truth/D"], float), float(data["truth/sigma2"])
    m = dict(f0_traj_rmse=float(np.sqrt(np.mean((fixed_grid - np.asarray(data["test/f0"]) @ Pt.T) ** 2))))
    if D is not None:
        Q = Z(grid)
        w = np.sqrt(np.r_[0.5, np.ones(len(grid) - 2), 0.5])[:, None]
        A = np.linalg.lstsq(w * Q, w * Pt, rcond=None)[0]  # Q A ~= Psi_true
        Dproj = A @ Dt @ A.T
        m.update(kernel_rmse=float(np.sqrt(np.mean((Q @ D @ Q.T - Pt @ Dt @ Pt.T) ** 2))),
                 D_proj_error=float(np.linalg.norm(D - Dproj)), D_projected_truth=Dproj.tolist(),
                 sigma2_abs_error=abs(float(s2) - st))
    return m


# ------------------------------------------------------------------ candidates
# Each fit_* returns (predict, meta, fit_wall, fit_cpu). predict() -> dict with
# fixed_target, fixed_obs, Z, D, sigma2 and fixed_grid (callable on a time grid).

def lin_Z(t):
    t = np.asarray(t, float)
    return np.column_stack([np.ones(len(t)), t])


def fit_lmm(data, path, cfg, out):
    lc = cfg["comparison"]["lmm"]
    out.mkdir(parents=True, exist_ok=True)
    w0 = time.perf_counter()
    subprocess.run([lc["rscript"], lc["r_script"], path, str(out), lc["lmm_functions"]], check=True,
                   stdout=open(out / "lmm.log", "w"), stderr=subprocess.STDOUT)
    process_wall = time.perf_counter() - w0
    fit = json.loads((out / "lmm_fit.json").read_text())
    D, s2 = np.asarray(fit["D"], float), float(fit["sigma2"])
    coef = np.loadtxt(out / "test_fixed_coefficients.csv", delimiter=",", skiprows=1)

    def predict():
        ids, t = np.asarray(data["test/obs_subject"], int), np.asarray(data["test/obs_t"], float)
        targets = np.asarray(data["test/targets"], float)
        return dict(fixed_target=coef @ lin_Z(targets).T,
                    fixed_obs=np.einsum("ij,ij->i", lin_Z(t), coef[ids]),
                    Z=lin_Z, D=D, sigma2=s2, fixed_grid=lambda g: coef @ lin_Z(g).T,
                    extra_predict_wall=fit["predict_wall_seconds"], extra_predict_cpu=fit["predict_cpu_seconds"])
    meta = dict(estimated_D=D.tolist(), estimated_sigma2=s2, singular=fit["singular"],
                n_fixed_parameters=fit["n_fixed_parameters"], lme4_version=fit["lme4_version"],
                r_process_wall_seconds_incl_startup_and_loading=process_wall)
    return predict, meta, float(fit["fit_wall_seconds"]), float(fit["fit_cpu_seconds"])


def fit_nn(data, cfg, rep, out):
    import torch
    from model.network import FixedEffectNet, y_scale, decay_groups
    from train_nn_only_v3 import observed_arrays, features
    net, tc = merged(cfg, "nn")
    w0, c0 = time.perf_counter(), cpu_seconds()
    seed = int(tc["seed"]) + rep
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(tc["torch_num_threads"]))
    torch.set_default_dtype(torch.float64)
    train, val = observed_arrays(data, "train"), observed_arrays(data, "val")
    xtr, _, ttr, _, groups = train
    p = xtr.shape[1]
    xm, xs = (xtr.mean(0), xtr.std(0)) if net.get("standardize_x", True) else (np.zeros(p), np.ones(p))
    xs = np.where(xs < 1e-10, 1.0, xs)
    tm, ts = float(ttr.mean()), max(float(ttr.std()), 1e-10)
    T = lambda a: torch.as_tensor(a, dtype=torch.float64)
    ys = y_scale(data)  # fit y / ys; outputs are mapped back below
    Xtr, ytr = T(features(xtr, train[1], ttr, xm, xs, tm, ts)), T(train[3] / ys)
    Xva, yva = T(features(val[0], val[1], val[2], xm, xs, tm, ts)), T(val[3] / ys)
    model = FixedEffectNet(p=p + 1, output_dim=1, hidden_dims=tuple(net["hidden_dims"]),
                           dropout=float(net["dropout"])).double()
    opt = torch.optim.AdamW(decay_groups(model, tc["weight_decay"]), lr=float(tc["learning_rate"]))
    n, bs, mean_visits = len(groups), int(tc["batch_size"]), len(ytr) / len(groups)
    rng = np.random.default_rng(seed)

    def mse(X, y):
        model.eval()
        with torch.no_grad():
            return float((model(X).squeeze(-1) - y).square().mean())
    best, bad, best_epoch = float("inf"), 0, -1
    for epoch in range(1, int(tc["epochs"]) + 1):
        model.train()
        order = rng.permutation(n)
        for s in range(0, n, bs):
            sub = order[s:s + bs]
            idx = torch.as_tensor(np.concatenate([groups[i] for i in sub]), dtype=torch.long)
            loss = (model(Xtr[idx]).squeeze(-1) - ytr[idx]).square().sum() / (len(sub) * mean_visits)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        v = mse(Xva, yva)
        if v < best - 1e-8:
            best, best_epoch, bad = v, epoch, 0
            state = {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
        if bad >= int(tc["patience"]):
            break
    model.load_state_dict(state)
    model.eval()
    fit_wall, fit_cpu = time.perf_counter() - w0, cpu_seconds() - c0

    def grid_pred(x, times):
        ids = np.repeat(np.arange(len(x)), len(times))
        with torch.no_grad():
            z = model(T(features(x, ids, np.tile(times, len(x)), xm, xs, tm, ts))).squeeze(-1).numpy()
        return z.reshape(len(x), len(times)) * ys

    def predict():
        x = np.asarray(data["test/x"], float)
        with torch.no_grad():
            fobs = model(T(features(x, np.asarray(data["test/obs_subject"], int),
                                    np.asarray(data["test/obs_t"], float), xm, xs, tm, ts))).squeeze(-1).numpy() * ys
        return dict(fixed_target=grid_pred(x, np.asarray(data["test/targets"], float)), fixed_obs=fobs,
                    Z=None, D=None, sigma2=None, fixed_grid=lambda g: grid_pred(x, g))
    meta = dict(best_epoch=best_epoch, val_mse=best * ys ** 2, val_criterion=best, y_scale=ys,
                hidden_dims=list(net["hidden_dims"]), learning_rate=float(tc["learning_rate"]),
                weight_decay=float(tc["weight_decay"]), dropout=float(net["dropout"]), history_used=False)
    return predict, meta, fit_wall, fit_cpu


def fit_lmmnn(data, cfg, rep, out):
    lc = cfg["comparison"]["lmmnn"]
    net, tc = merged(cfg, "lmmnn")
    backend_dir = lc["backend_dir"]
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(int(tc["torch_num_threads"]))
    tf.config.threading.set_inter_op_parallelism_threads(int(tc["torch_num_threads"]))
    import dynamic_lmmnn as backend
    from train_lmmnn_v3 import split_arrays, to_frame, features, refit_validation
    from model.network import y_scale
    w0, c0 = time.perf_counter(), cpu_seconds()
    tr, va = split_arrays(data, "train"), split_arrays(data, "val")
    ys = y_scale(data)  # the network fits y / ys; means x ys and (D, sigma2) x ys^2 on the way out
    on_scale = lambda a: a[:3] + (a[3] / ys,) + a[4:]
    p = tr[0].shape[1]
    cols = [f"X{i}" for i in range(p)] + ["t_nn"]
    opts = SimpleNamespace(seed=int(tc["seed"]) + rep, neurons=list(net["hidden_dims"]),
                           dropouts=[float(net["dropout"])] * len(net["hidden_dims"]), activation="relu",
                           l2_lambda=float(lc.get("l2_lambda", 0.0)), weight_decay=float(tc["weight_decay"]),
                           lr=float(tc["learning_rate"]),
                           batch_patients=int(tc["batch_size"]), epochs=int(tc["epochs"]),
                           patience=int(tc["patience"]), log_every=10 ** 9)

    def fit_mean(arrays):
        """Train on `arrays` with early stopping on validation -> (predict, D, sigma2, epochs, best val NLL)."""
        x, t = arrays[0], arrays[2]
        xm, xs = (x.mean(0), x.std(0)) if net.get("standardize_x", True) else (np.zeros(p), np.ones(p))
        xs = np.where(xs < 1e-10, 1.0, xs)
        scaler = (xm, xs, float(t.mean()), max(float(t.std()), 1e-10))
        model, D, s2, epochs, best = backend.fit_model(to_frame(on_scale(arrays), scaler, cols),
                                                       to_frame(on_scale(va), scaler, cols, offset=len(x)),
                                                       cols, opts, n_coeff=2)

        def nn_pred(xx, ids, tt):
            z = features(xx, ids, tt, scaler).astype(np.float32)
            return np.asarray(model.predict(z, batch_size=4096, verbose=0), float).reshape(-1) * ys
        return nn_pred, np.asarray(D, float) * ys ** 2, float(s2) * ys ** 2, int(epochs), float(best)

    nn_pred, D, s2, epochs, best = fit_mean(tr)
    joint_D, joint_s2, refit, folds = D, s2, None, None
    if lc["covariance"] == "crossfit":  # out-of-fold residuals of all training subjects, same folds as ours
        k = int(cfg["covariance"]["n_folds"])
        fold_id = assign_folds(len(tr[0]), k, opts.seed)
        oof, folds = np.full(len(tr[3]), np.nan), []
        for j in range(k):
            fold_pred, _, _, fold_epochs, fold_best = fit_mean(
                split_arrays(train_subset(data, np.flatnonzero(fold_id != j)), "train"))
            rows = fold_id[tr[1]] == j
            oof[rows] = fold_pred(tr[0], tr[1][rows], tr[2][rows])
            folds.append(dict(fold=j, n_held_out=int((fold_id == j).sum()), epochs=fold_epochs,
                              best_val_nll=fold_best))
        D, s2, refit = refit_validation(tr, oof, D, s2)
        np.savez_compressed(out / "crossfit.npz", fold_id=fold_id, train_fixed_obs=oof)
    elif lc["covariance"] == "refit_val":
        D, s2, refit = refit_validation(va, nn_pred(va[0], va[1], va[2]), D, s2)
    fit_wall, fit_cpu = time.perf_counter() - w0, cpu_seconds() - c0

    def grid_pred(xx, times):
        return nn_pred(xx, np.repeat(np.arange(len(xx)), len(times)),
                       np.tile(times, len(xx))).reshape(len(xx), len(times))

    def predict():
        xx = np.asarray(data["test/x"], float)
        return dict(fixed_target=grid_pred(xx, np.asarray(data["test/targets"], float)),
                    fixed_obs=nn_pred(xx, np.asarray(data["test/obs_subject"], int),
                                      np.asarray(data["test/obs_t"], float)),
                    Z=lin_Z, D=D, sigma2=s2, fixed_grid=lambda g: grid_pred(xx, g))
    meta = dict(epochs=epochs, best_val_nll=float(best), covariance=lc["covariance"],
                joint_D=joint_D.tolist(), joint_sigma2=joint_s2, crossfit_folds=folds,
                estimated_D=D.tolist(), estimated_sigma2=s2, l2_lambda=float(lc.get("l2_lambda", 0.0)),
                hidden_dims=list(net["hidden_dims"]), learning_rate=opts.lr, weight_decay=opts.weight_decay,
                dropout=float(net["dropout"]), y_scale=ys, val_criterion=float(best),
                covariance_refit=None if refit is None else dict(original_nll=refit["original_nll"],
                                                                 refit_nll=refit["refit_nll"]))
    return predict, meta, fit_wall, fit_cpu


def fit_lstm(data, cfg, rep, out):
    # the LSTM predicts cold / warm directly (key "dynamic"): no fixed mean + BLUP split
    import train_lstm_v3
    return train_lstm_v3.fit_lstm(data, cfg, rep, out)


def fit_ours(data, cfg, rep, out, overwrite):
    w0, c0 = time.perf_counter(), cpu_seconds()
    basis, grid, psi, bmeta = stage_basis(data, cfg, out / "basis", overwrite)
    cached = bool(bmeta.get("cached"))
    seed = int(cfg["training"]["seed"]) + rep
    fhat, Dj, sj, tmeta = stage_network(data, basis, cfg, seed, out / "network")
    D, s2, diag = stage_covariance(data, basis, Dj, sj, cfg, seed, out / "network")
    D = np.asarray(D, float)
    fit_wall, fit_cpu = time.perf_counter() - w0, cpu_seconds() - c0
    if cached:  # count the original PACE fit time, as in run_final_model.py
        fit_wall += bmeta["fit_wall_seconds"]
        fit_cpu += bmeta["fit_cpu_seconds"]
    f = fhat["test"]

    def predict():
        t = np.asarray(data["test/obs_t"], float)
        ids = np.asarray(data["test/obs_subject"], int)
        return dict(fixed_target=f @ basis(np.asarray(data["test/targets"], float)).T,
                    fixed_obs=np.einsum("ij,ij->i", basis(t), f[ids]),
                    Z=basis, D=D, sigma2=float(s2), fixed_grid=lambda g: f @ basis(g).T)
    meta = dict(best_epoch=tmeta["best_epoch"], epochs_run=tmeta["epochs_run"],
                joint_D=Dj.tolist(), estimated_D=D.tolist(),
                estimated_sigma2=float(s2), basis_cached=cached,
                hidden_dims=list(cfg["network"]["hidden_dims"]),
                covariance_refit_split=cfg["covariance"]["refit_split"],
                crossfit_folds=None if diag is None else diag.get("folds"),
                mean_bandwidth=bmeta.get("mean_bandwidth"), cov_bandwidth=bmeta.get("cov_bandwidth"),
                learning_rate=float(cfg["training"]["learning_rate"]),
                weight_decay=float(cfg["training"]["weight_decay"]), dropout=float(cfg["network"]["dropout"]),
                y_scale=tmeta["y_scale"], val_criterion=tmeta["joint_val_nll_per_subject"])
    return predict, meta, fit_wall, fit_cpu


# ------------------------------------------------------------------ one dataset

def run_dataset(job):
    scenario, rep, path, cfg, models, overwrite = job
    from simulate_dataset_v3 import load_dataset
    root = Path(cfg["comparison"]["output_dir"]) / scenario / f"rep{rep:03d}"
    todo = [m for m in models if overwrite or not (root / m / "metrics.json").exists()]
    results = {m: json.loads((root / m / "metrics.json").read_text()) for m in models if m not in todo}
    if "ours" in results:
        warn_stale(root / "ours", results["ours"]["details"]["covariance_refit_split"],
                   cfg["covariance"]["refit_split"])
    if "lmmnn" in results:
        warn_stale(root / "lmmnn", results["lmmnn"]["details"]["covariance"], cfg["comparison"]["lmmnn"]["covariance"])
    if not todo:
        return results
    tuned = load_tuned(cfg)
    data = load_dataset(path)  # loaded once, shared, not timed
    truth = dict(targets=np.asarray(data["test/targets"], float),
                 X=np.asarray(data["test/X_target"], float) if "test/X_target" in data else None)
    grid = np.linspace(0.0, 1.0, int(cfg["basis"]["grid_size"]))
    base_cfg = cfg
    for m in todo:
        out = root / m
        out.mkdir(parents=True, exist_ok=True)
        hp = None
        if tuned is not None and m in TUNED_MODELS:
            hp = tuned.get(scenario, {}).get(m)
            if hp is None:
                raise KeyError(f"No tuned hyperparameters for {scenario} / {m}: run tune_hyperparams.py")
        cfg = with_hparams(base_cfg, m, hp)
        if m == "lmm":
            predict, meta, fw, fc = fit_lmm(data, path, cfg, out)
        elif m == "nn":
            predict, meta, fw, fc = fit_nn(data, cfg, rep, out)
        elif m == "lmmnn":
            predict, meta, fw, fc = fit_lmmnn(data, cfg, rep, out)
        elif m == "lstm":
            predict, meta, fw, fc = fit_lstm(data, cfg, rep, out)
        else:
            predict, meta, fw, fc = fit_ours(data, cfg, rep, out, overwrite)
        w0, c0 = time.perf_counter(), cpu_seconds()
        fixed = predict()
        pred = fixed["dynamic"] if "dynamic" in fixed else dynamic_from_fixed(data, fixed, cfg)
        pw, pcpu = time.perf_counter() - w0, cpu_seconds() - c0
        pw += fixed.get("extra_predict_wall", 0.0)
        pcpu += fixed.get("extra_predict_cpu", 0.0)
        rows = score(pred, truth)
        est = estimation_metrics(data, cfg, grid, fixed["fixed_grid"](grid), fixed["Z"], fixed["D"], fixed["sigma2"])
        rec = dict(model=m, scenario=scenario, rep=rep, prediction=rows, estimation=est,
                   details=dict(meta, tuned_hparams=hp),
                   timing=dict(fit_wall_seconds=fw, fit_cpu_seconds=fc, predict_wall_seconds=pw,
                               predict_cpu_seconds=pcpu, total_wall_seconds=fw + pw,
                               total_cpu_seconds=fc + pcpu, data_loading_excluded=True))
        if cfg["prediction"]["save_predictions"]:
            np.savez_compressed(out / "predictions.npz", **{f"{k}__{f}": v[f] for k, v in pred.items()
                                                             for f in ("prediction", "targets")})
        (out / "metrics.json").write_text(json.dumps(rec, indent=2, allow_nan=False), encoding="utf-8")
        results[m] = rec
        ex = " ".join(f"{r['setting']}={r.get('rmse', float('nan')):.3f}" for r in rows)
        print(f"[{m:5s}] {scenario} rep{rep:03d}  {ex}  fit={fw:.1f}s predict={pw:.2f}s", flush=True)
    return results


# ------------------------------------------------------------------ summary

def summarize(all_results, cfg, models):
    import pandas as pd
    out = Path(cfg["comparison"]["output_dir"]) / "summary"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for res in all_results:
        for m, r in res.items():
            if m not in models:
                continue
            row = dict(scenario=r["scenario"], rep=r["rep"], model=m)
            for p in r["prediction"]:
                if "rmse" in p:
                    row[f"rmse_{p['setting']}"] = p["rmse"]
            row.update({k: v for k, v in r["estimation"].items() if not isinstance(v, list)})
            row.update({k: v for k, v in r["timing"].items() if k.endswith("seconds")})
            rows.append(row)
    per = pd.DataFrame(rows)
    per.to_csv(out / "per_rep.csv", index=False)
    num = [c for c in per.columns if c not in ("scenario", "rep", "model")]
    g = per.groupby(["scenario", "model"])[num]
    agg = g.mean().add_suffix("_mean").join((g.std(ddof=1) / np.sqrt(g.size().to_numpy()[:, None])).add_suffix("_se"))
    agg.insert(0, "n_reps", per.groupby(["scenario", "model"]).size())
    agg = agg.reset_index()
    agg.to_csv(out / "summary_by_scenario.csv", index=False)

    settings = [c[len("rmse_"):] for c in per.columns if c.startswith("rmse_")]
    pm = lambda r, c, d: "–" if pd.isna(r.get(f"{c}_mean")) else (
        f"{r[f'{c}_mean']:.{d}f}" + ("" if pd.isna(r.get(f"{c}_se")) else f" ± {r[f'{c}_se']:.{d}f}"))
    lines = ["# Model comparison", "",
             "Mean ± Monte-Carlo SE over reps. Prediction: RMSE vs the latent test trajectories. "
             "Time in seconds per dataset, "
             "data loading excluded (fit = all estimation steps; predict = test fixed effects + BLUP updates). "
             "NN has no random effects: its warm settings are matched horizons without updating. "
             "LSTM has no random effects either, but updates from the observed history through its state.", ""]
    head = (["Scenario", "Model", "reps"] + [f"RMSE {s}" for s in settings]
        + ["f0 traj RMSE", "Kernel RMSE", "D proj. error",
           "|σ²−σ²₀|", "Total (s)"])
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for sc in sorted(agg.scenario.unique()):
        for m in models:
            r = agg[(agg.scenario == sc) & (agg.model == m)]
            if r.empty:
                continue
            r = r.iloc[0]
            cells = [sc, LABELS[m], str(int(r.n_reps))] + [pm(r, f"rmse_{s}", 3) for s in settings] + [
                    pm(r, "f0_traj_rmse", 3),
                    pm(r, "kernel_rmse", 3),
                    pm(r, "D_proj_error", 3),
                    pm(r, "sigma2_abs_error", 3),
                    pm(r, "total_wall_seconds", 1)]
            lines.append("| " + " | ".join(cells) + " |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "CONFIG.yaml"))
    ap.add_argument("--models", nargs="+", choices=MODELS, help="override comparison.models")
    ap.add_argument("--data")
    ap.add_argument("--scenario", action="append")
    ap.add_argument("--rep", action="append", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--output-dir", help="override comparison.output_dir")
    args = ap.parse_args()
    cfg = load_comparison_config(args.config)
    if args.output_dir:
        cfg["comparison"]["output_dir"] = str(Path(args.output_dir).resolve())
    models = args.models or list(cfg["comparison"]["models"])
    overwrite = args.overwrite or bool(cfg.get("overwrite", False))
    workers = args.workers or int(cfg["comparison"].get("workers", cfg.get("workers", 1)))
    jobs = [(s, r, p, cfg, models, overwrite) for s, r, p in dataset_jobs(cfg, args)]
    print(f"Comparison: models={models}, {len(jobs)} dataset(s), {workers} worker(s) "
          f"-> {cfg['comparison']['output_dir']}", flush=True)
    if workers > 1 and len(jobs) > 1:
        with get_context("spawn").Pool(workers) as pool:
            results = pool.map(run_dataset, jobs, chunksize=1)
    else:
        results = [run_dataset(j) for j in jobs]
    summarize(results, cfg, models)


if __name__ == "__main__":
    main()
