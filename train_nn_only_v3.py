"""NN-only (ignore random effects) baseline for Simulation V3.

Input: [baseline x_i, observed time t_ij]; output: one scalar y_hat_ij.
Uses exactly the existing FixedEffectNet hidden stack but p+1 inputs and 1 output.
No time basis, random-effect covariance, subject ID feature, or test history
enters the fitted NN. Evaluate on the same latent test targets as Stage 2C.
Warm_025 and warm_050 are matched future horizons, NOT updated predictions.

Run from project root:
    python train_nn_only_v3.py --data data_v3/N500_basis-linear/rep000
"""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from simulate_dataset_v3 import load_dataset, load_config, true_basis
from evaluate_dynamic_prediction_v3 import SETTINGS, evaluate_predictions, compare_to_oracle


def observed_arrays(data, split):
    """Create observation-level features while preserving subject membership."""
    x = np.asarray(data[f"{split}/x"], dtype=np.float64)
    ids = np.asarray(data[f"{split}/obs_subject"], dtype=int)
    t = np.asarray(data[f"{split}/obs_t"], dtype=np.float64)
    y = np.asarray(data[f"{split}/obs_y"], dtype=np.float64)
    m = np.asarray(data[f"{split}/m"], dtype=int)
    if (x.ndim != 2 or m.shape != (len(x),) or len(x) == 0 or
            np.any(m < 1) or not (len(ids) == len(t) == len(y) == m.sum()) or
            np.any((ids < 0) | (ids >= len(x))) or
            not np.array_equal(np.bincount(ids, minlength=len(x)), m)):
        raise ValueError(f"Invalid subject or observation arrays for {split}")
    if not all(np.isfinite(arr).all() for arr in (x, t, y)):
        raise ValueError(f"Nonfinite covariate, time or outcome for {split}")
    order = np.argsort(ids, kind="stable")
    groups = np.split(order, np.cumsum(m)[:-1])
    return x, ids, t, y, groups


def features(x, ids, t, mean, std, t_mean, t_std):
    return np.column_stack(((x[ids] - mean) / std, (t - t_mean) / t_std))


def static_prediction_results(data, pred):
    """Use Stage 2C masks and latent target; never use test observed y."""
    targets = np.asarray(data["test/targets"], float)
    truth = np.asarray(data["test/X_target"], float)
    pred = np.asarray(pred, float)
    n = len(data["test/x"])
    if pred.shape != truth.shape or pred.shape != (n, len(targets)):
        raise ValueError("Unexpected prediction shape")
    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError("Nonfinite predictions or targets")
    results = {}
    for name, cutoff in SETTINGS.items():
        mask = np.ones(len(targets), bool) if cutoff is None else targets > cutoff
        p = pred[:, mask]
        err = (p - truth[:, mask])**2
        results[name] = dict(prediction=p, targets=targets[mask],
                             subject_mse=err.mean(axis=1), mse=float(err.mean()),
                             n_subjects=n, n_targets=int(mask.sum()), n_pairs=int(err.size),
                             n_zero_history=n, mean_history=0.0)
    return results


def run(args):
    # PyTorch is needed only for training; NumPy evaluation functions are reusable.
    import torch
    from model.network import FixedEffectNet

    cfg = load_config(args.dgp_config)
    with open(args.model_config, encoding="utf-8") as f:
        mc = yaml.safe_load(f)
    data = load_dataset(args.data)
    sc, rep = data["meta/scenario"], int(data["meta/rep"])
    out = Path(args.output) if args.output else Path(args.output_root)/sc["name"]/f"rep{rep:03d}"
    if (out/"metrics.json").exists() or (out/"checkpoint.pt").exists():
        raise FileExistsError(f"Existing NN-only result: {out}; use a new output path")

    seed = int(mc.get("seed", 20261120)) + rep
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(mc.get("torch_num_threads", 1)))
    torch.set_default_dtype(torch.float64)
    device = torch.device("cpu")

    train = observed_arrays(data, "train")
    val = observed_arrays(data, "val")
    train_x, _, train_t, _, groups = train
    p = train_x.shape[1]
    if mc.get("standardize_x", True):
        x_mean, x_std = train_x.mean(axis=0), train_x.std(axis=0)
        x_std = np.where(x_std < 1e-10, 1., x_std)
    else:
        x_mean, x_std = np.zeros(p), np.ones(p)
    # Scale time using observed training visits only, not val/test or target outcomes.
    if args.raw_time:
        t_mean, t_std = 0., 1.
    else:
        t_mean, t_std = float(train_t.mean()), float(train_t.std())
        t_std = t_std if t_std > 1e-10 else 1.
    def as_tensor(x):
        return torch.as_tensor(x, dtype=torch.float64, device=device)
    def tensors(split):
        x, ids, t, y, _ = split
        return as_tensor(features(x, ids, t, x_mean, x_std, t_mean, t_std)), as_tensor(y)

    Xtr, ytr = tensors(train)
    Xva, yva = tensors(val)
    net = mc["network"]
    model = FixedEffectNet(p=p+1, output_dim=1,
                           hidden_dims=tuple(net["hidden_dims"]),
                           dropout=float(net["dropout"])).to(device).double()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(mc["learning_rate"]),
                                  weight_decay=float(mc["weight_decay"]))
    n_train = len(groups)
    batch_size = int(mc["batch_size"])
    mean_visits = len(ytr) / n_train
    # Subject batches, as in proposed model. Fixed normalizer preserves the
    # observation-level MSE objective despite variable visits per subject.
    shuffle = np.random.default_rng(seed)
    best = float("inf")
    best_state = None
    bad_epochs = 0
    history = []

    def mse(X, y):
        model.eval()
        with torch.no_grad():
            err = model(X).squeeze(-1)-y
            return float(err.square().mean().item())

    for epoch in range(1, int(mc["epochs"])+1):
        model.train()
        order = shuffle.permutation(n_train)
        for start in range(0, n_train, batch_size):
            subjects = order[start:start+batch_size]
            idx = torch.as_tensor(np.concatenate([groups[i] for i in subjects]),
                                  dtype=torch.long, device=device)
            pred = model(Xtr[idx]).squeeze(-1)
            loss = (pred-ytr[idx]).square().sum()/(len(subjects)*mean_visits)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        train_mse, val_mse = mse(Xtr, ytr), mse(Xva, yva)
        if not np.isfinite(train_mse) or not np.isfinite(val_mse):
            raise RuntimeError(f"Nonfinite MSE at epoch {epoch}")
        history.append(dict(epoch=epoch, train_mse=train_mse, val_mse=val_mse))
        if val_mse < best-1e-8:
            best, best_epoch = val_mse, epoch
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch={epoch:3d} train_MSE={train_mse:.6f} val_MSE={val_mse:.6f}", flush=True)
        if bad_epochs >= int(mc["patience"]):
            break
    if best_state is None:
        raise RuntimeError("No finite validation checkpoint")
    model.load_state_dict(best_state)
    model.eval()

    def predict_grid(x, times):
        x, times = np.asarray(x), np.asarray(times)
        ids = np.repeat(np.arange(len(x)), len(times))
        t = np.tile(times, len(x))
        pred = []
        with torch.no_grad():
            for start in range(0, len(ids), 8192):
                sl = slice(start, start+8192)
                X = features(x, ids[sl], t[sl], x_mean, x_std, t_mean, t_std)
                pred.append(model(as_tensor(X)).squeeze(-1).cpu().numpy())
        return np.concatenate(pred).reshape(len(x), len(times))

    # Simulation-only truth is used strictly AFTER model selection.
    targets = np.asarray(data["test/targets"])
    predictions = predict_grid(data["test/x"], targets)
    result = static_prediction_results(data, predictions)
    true = lambda t: true_basis(sc, cfg, t)
    oracle = evaluate_predictions(data, true, data["test/f0"], data["truth/D"], data["truth/sigma2"])
    rows = [dict(scenario=sc["name"], rep=rep, n_train=sc["n_train"], true_basis=sc["basis"],
                 method="nn_only", version="original", history_used=False, **r)
            for r in compare_to_oracle(result, oracle)]
    grid = np.linspace(0,1,int(cfg["truth_grid_size"]))
    est_mean = predict_grid(data["test/x"], grid)
    true_mean = np.asarray(data["test/f0"]) @ true(grid).T
    fixed_rmse = float(np.sqrt(np.mean((est_mean-true_mean)**2)))
    nparams = sum(p.numel() for p in model.parameters() if p.requires_grad)
    meta = dict(method="nn_only", scenario=sc["name"], rep=rep, n_train=n_train,
                n_val=len(val[-1]), n_test=len(predictions), seed=seed,
                hidden_dims=net["hidden_dims"], dropout=float(net["dropout"]),
                input_dim=p+1, output_dim=1, neural_parameters=nparams,
                best_epoch=best_epoch, train_mse=mse(Xtr,ytr), val_mse=best,
                test_fixed_trajectory_rmse=fixed_rmse, time_mean=t_mean, time_std=t_std,
                history_used=False, prediction_note="Warm labels denote matched horizons; no updating.",
                prediction=rows)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out/"prediction_metrics.csv", index=False)
    pd.DataFrame(history).to_csv(out/"history.csv", index=False)
    np.save(out/"test_cold_pred.npy", predictions)
    np.save(out/"test_cold_times.npy", targets)
    torch.save(dict(model_state=best_state, input_mean=as_tensor(x_mean),
                    input_std=as_tensor(x_std), time_mean=t_mean, time_std=t_std,
                    input_dim=p+1, network_config=dict(hidden_dims=net["hidden_dims"],
                    dropout=net["dropout"], output_dim=1)), out/"checkpoint.pt")
    (out/"metrics.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    print(pd.DataFrame(rows)[["setting","mse","oracle_mse","excess_mse"]].to_string(index=False))
    print(f"Fixed trajectory RMSE: {fixed_rmse:.6f}; NN parameters: {nparams}")
    print(f"Saved to {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--dgp-config", default="config_v3.yaml")
    p.add_argument("--model-config", default="config_model_v3.yaml")
    p.add_argument("--output-root", default="results_v3/nn_only")
    p.add_argument("--output")
    p.add_argument("--raw-time", action="store_true", help="Keep t in original [0,1] units")
    run(p.parse_args())


if __name__ == "__main__":
    main()
