"""Fit the recurrent baseline (model/lstm.py, GRU cell) on one dataset.

Plugged into run_comparison.py as model "lstm" (name kept; the cell is a GRU); run it from
this folder:
    python run_comparison.py --models lstm --scenario N500_nonlinear --rep 0
Hyperparameters: CONFIG.yaml -> comparison.lstm (batch_size / epochs / patience fall back
to `training`). Seed / threads come from `training`.

Training uses only train (fit) and val (early stopping) observations: for each
subject a random cutoff splits the visits into history (t <= c) and targets (t > c),
and the loss is the MSE on the noisy target y / s (s = training SD of y, as for the other
networks; biases are not weight-decayed). Early stopping uses the validation MSE over every
possible history split, not the evaluation cutoffs. Test predictions condition on the
test visits with t <= cutoff and are scored against the latent trajectory.
"""
from __future__ import annotations

import csv
import os
import random
import time

import numpy as np


# ------------------------------------------------------------------ visit sequences
# Batches for model/lstm.py: per subject the history visits (t <= cutoff, time-sorted) become
# step tokens [t, y_std, dt] and the query times are predicted. y is on the standardized scale.

class SubjectSequences:
    """Per-subject visit sequences of one split, sorted by time; x and y standardized."""

    def __init__(self, data, split, xm, xs, ym, ys):
        self.x = (np.asarray(data[f"{split}/x"], float) - xm) / xs
        n = len(self.x)
        ids = np.asarray(data[f"{split}/obs_subject"], int)
        t = np.asarray(data[f"{split}/obs_t"], float)
        y = (np.asarray(data[f"{split}/obs_y"], float) - ym) / ys
        order = np.lexsort((t, ids))  # by subject, then time
        groups = np.split(order, np.cumsum(np.bincount(ids, minlength=n))[:-1])
        self.t = [t[g] for g in groups]
        self.y = [y[g] for g in groups]

    def __len__(self):
        return len(self.x)


def history_length(t, cutoff):
    """Number of visits with t <= cutoff (t sorted); 0 for the cold start (cutoff None)."""
    return 0 if cutoff is None else int(np.searchsorted(t, cutoff, side="right"))


def make_batch(seqs, idx, ks, queries, targets, dtype):
    """Subjects idx with the first ks[j] visits as history, predicting at queries[j]
    (targets[j] on the standardized y scale, or None). Queries are zero-padded; mask marks real ones."""
    import torch
    B = len(idx)
    L, Q = max(ks, default=0), max((len(q) for q in queries), default=0)
    steps = np.zeros((B, L, 3))
    t_last = np.zeros(B)
    qs, tg, mask = np.zeros((B, Q)), np.zeros((B, Q)), np.zeros((B, Q), bool)
    for j, (i, k) in enumerate(zip(idx, ks)):
        if k:
            t = seqs.t[i][:k]
            steps[j, :k, 0] = t
            steps[j, :k, 1] = seqs.y[i][:k]
            steps[j, :k, 2] = np.diff(t, prepend=0.0)  # time since previous visit (first: t itself)
            t_last[j] = t[-1]
        q = np.asarray(queries[j], float)
        qs[j, :len(q)] = q
        mask[j, :len(q)] = True
        if targets is not None:
            tg[j, :len(q)] = targets[j]
    as_t = lambda a: torch.as_tensor(a, dtype=dtype)
    return dict(x=as_t(seqs.x[list(idx)]), steps=as_t(steps), lengths=torch.as_tensor(ks, dtype=torch.long),
                t_last=as_t(t_last), queries=as_t(qs), targets=as_t(tg), mask=torch.as_tensor(mask))


def training_batch(seqs, idx, rng, cold_prob, dtype):
    """Random split per subject: with probability cold_prob no history (all visits are targets),
    otherwise the first k visits (1 <= k < m) are history and the remaining ones are targets."""
    ks = []
    for i in idx:
        m = len(seqs.t[i])
        ks.append(0 if m < 2 or rng.random() < cold_prob else int(rng.integers(1, m)))
    return make_batch(seqs, idx, ks, [seqs.t[i][k:] for i, k in zip(idx, ks)],
                      [seqs.y[i][k:] for i, k in zip(idx, ks)], dtype)


def all_split_batches(seqs, bs, dtype):
    """Validation batches over every possible history split: for each subject and each
    k = 0..m-1, the first k visits are history and the remaining ones are targets. Not tied to
    the evaluation cutoffs (prediction.history_cutoffs), so early stopping does not target them."""
    rows = [(i, k) for i in range(len(seqs)) for k in range(len(seqs.t[i]))]
    out = []
    for s in range(0, len(rows), bs):
        idx, ks = zip(*rows[s:s + bs])
        out.append(make_batch(seqs, idx, list(ks), [seqs.t[i][k:] for i, k in zip(idx, ks)],
                              [seqs.y[i][k:] for i, k in zip(idx, ks)], dtype))
    return out


# ------------------------------------------------------------------ fit / predict

def prediction_settings(cfg):
    """Same (name, cutoff) list as run_final_model.dynamic_predict / run_comparison.dynamic_from_fixed."""
    pc = cfg["prediction"]
    return ([("cold", None)] if pc["cold"] else []) + [
        (f"warm_{int(round(float(c) * 100)):03d}", float(c)) for c in pc["history_cutoffs"]]


def _cpu_seconds():
    t = os.times()
    return t.user + t.system + t.children_user + t.children_system


def recurrent_config(cfg):
    """comparison.lstm; batch_size / epochs / patience fall back to `training`."""
    lc = dict(cfg["comparison"]["lstm"])
    for k in ("batch_size", "epochs", "patience"):
        lc.setdefault(k, cfg["training"][k])
    return lc


def fit_lstm(data, cfg, rep, out):
    """Returns (predict, meta, fit_wall, fit_cpu); predict() gives the dynamic predictions directly
    under key "dynamic" (no BLUP step), plus the cold-start curve as fixed_grid."""
    import torch
    from model.lstm import RecurrentTrajectoryModel
    from model.network import y_scale, decay_groups

    lc, tc = recurrent_config(cfg), cfg["training"]
    w0, c0 = time.perf_counter(), _cpu_seconds()
    seed = int(tc["seed"]) + rep
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(tc["torch_num_threads"]))
    dtype = torch.float64
    # Create weights in float64 regardless of the global default dtype (other models in the same
    # process, e.g. nn / ours, switch it); otherwise the initial weights depend on run order.
    torch.set_default_dtype(dtype)

    xtr = np.asarray(data["train/x"], float)
    xm, xs = xtr.mean(0), xtr.std(0)
    xs = np.where(xs < 1e-10, 1.0, xs)
    ym, ys = 0.0, y_scale(data)  # y / training SD, no centering (same as the other networks)
    train, val = (SubjectSequences(data, s, xm, xs, ym, ys) for s in ("train", "val"))
    settings = prediction_settings(cfg)
    bs = int(lc["batch_size"])
    val_batches = all_split_batches(val, bs, dtype)

    model = RecurrentTrajectoryModel(p=xtr.shape[1], x_hidden=lc["x_hidden"], embed_dim=int(lc["embed_dim"]),
                                lstm_hidden=int(lc["lstm_hidden"]), decoder_hidden=lc["decoder_hidden"],
                                dropout=float(lc["dropout"]),
                                x_dropout=float(lc.get("x_dropout", 0.0))).to(dtype)
    opt = torch.optim.AdamW(decay_groups(model, lc["weight_decay"]), lr=float(lc["learning_rate"]))
    rng = np.random.default_rng(seed)
    forward = lambda b: model(b["x"], b["steps"], b["lengths"], b["t_last"], b["queries"])

    def val_mse():
        model.eval()
        se = cnt = 0.0
        with torch.no_grad():
            for b in val_batches:
                d = (forward(b) - b["targets"])[b["mask"]]
                se, cnt = se + float(d.square().sum()), cnt + d.numel()
        return se / cnt  # on the y / ys scale

    n, k = len(train), int(lc["samples_per_subject"])
    best, best_epoch, bad, history, state = float("inf"), -1, 0, [], None
    for epoch in range(1, int(lc["epochs"]) + 1):
        model.train()
        order = np.concatenate([rng.permutation(n) for _ in range(k)])
        tot = cnt = 0.0
        for s in range(0, len(order), bs):
            b = training_batch(train, order[s:s + bs], rng, float(lc["cold_prob"]), dtype)
            d = (forward(b) - b["targets"])[b["mask"]]
            loss = d.square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite LSTM loss at epoch {epoch}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot, cnt = tot + loss.item() * d.numel(), cnt + d.numel()
        v = val_mse()
        history.append(dict(epoch=epoch, train_mse_std=tot / cnt, val_mse_std=v))
        if v < best - 1e-8:
            best, best_epoch, bad = v, epoch, 0
            state = {kk: vv.detach().clone() for kk, vv in model.state_dict().items()}
        else:
            bad += 1
        if bad >= int(lc["patience"]):
            break
    if state is None:
        raise RuntimeError("No finite validation loss")
    model.load_state_dict(state)
    model.eval()
    fit_wall, fit_cpu = time.perf_counter() - w0, _cpu_seconds() - c0

    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model_state=state, config=dict(lc), x_mean=torch.as_tensor(xm), x_std=torch.as_tensor(xs),
                    y_mean=ym, y_std=ys, best_epoch=best_epoch), out / "checkpoint.pt")
    with open(out / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)

    test = SubjectSequences(data, "test", xm, xs, ym, ys)
    nt = len(test)

    def run(ks, q, chunk=1024):
        """Predict at query times q for every test subject, given history lengths ks."""
        res = []
        with torch.no_grad():
            for s in range(0, nt, chunk):
                idx = list(range(s, min(nt, s + chunk)))
                b = make_batch(test, idx, ks[s:s + chunk], [q] * len(idx), None, dtype)
                res.append(forward(b).numpy()[:, :len(q)])
        return np.concatenate(res) * ys + ym

    def predict():
        targets = np.asarray(data["test/targets"], float)
        dyn = {}
        for name, c in settings:
            q = targets if c is None else targets[targets > c]
            ks = [history_length(test.t[i], c) for i in range(nt)]
            dyn[name] = dict(prediction=run(ks, q), targets=q, history_counts=np.asarray(ks))
        cold = lambda g: run([0] * nt, np.asarray(g, float))
        return dict(dynamic=dyn, fixed_target=cold(targets), fixed_obs=None,
                    Z=None, D=None, sigma2=None, fixed_grid=cold)

    meta = dict(best_epoch=best_epoch, epochs_run=len(history), val_mse_std=best, val_criterion=best, y_scale=ys,
                learning_rate=float(lc["learning_rate"]),
                n_parameters=int(sum(p.numel() for p in model.parameters())),
                history_used=True, **{kk: lc[kk] for kk in ("x_hidden", "embed_dim", "lstm_hidden",
                                                            "decoder_hidden", "dropout", "weight_decay")}, x_dropout=lc.get("x_dropout", 0.0), cell="gru")
    return predict, meta, fit_wall, fit_cpu