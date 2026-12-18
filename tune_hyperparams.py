"""Select learning_rate / weight_decay / dropout for every network model on validation data only.

The same grid (CONFIG.yaml -> comparison.tuning.grid) is searched for nn, lmmnn, lstm (GRU cell)
and ours, on the datasets comparison.tuning.reps of every scenario. Each candidate is scored by
the model's own early-stopping criterion on the validation split (never the test split):

  nn     validation MSE of y / s
  lmmnn  validation marginal NLL (main network fit only; the covariance refit is not involved)
  lstm   validation MSE of y / s over every possible history split
  ours   joint validation NLL per subject of the network stage (PACE basis fitted once per dataset)

(s = training SD of y.) Criteria are compared within a model only. The candidate with the lowest
criterion averaged over the tuning reps is written to <comparison.output_dir>/tuning/selected.json,
which run_comparison.py then applies to every rep of that scenario.

  python tune_hyperparams.py [--config CONFIG.yaml] [--scenario N500_nonlinear] [--workers 6]
  python run_comparison.py   (same --config / --output-dir)
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np

import run_comparison as rc


def combos(grid):
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def tag(hp):
    return "_".join(f"{k}={v}" for k, v in hp.items())


def criterion(job):
    """Fit one (dataset, model, hyperparameters) candidate; return its validation criterion."""
    scenario, rep, path, cfg, model, hp = job
    from simulate_dataset_v3 import load_dataset
    out = rc.tuning_dir(cfg) / scenario / f"rep{rep:03d}" / model / tag(hp)
    done = out / "criterion.json"
    if done.exists():
        return json.loads(done.read_text())
    data = load_dataset(path)
    c = rc.with_hparams(cfg, model, hp)
    if model == "nn":
        val = rc.fit_nn(data, c, rep, out)[1]["val_criterion"]
    elif model == "lmmnn":
        c["comparison"]["lmmnn"]["covariance"] = "original"  # network fit only, no cross-fitting
        val = rc.fit_lmmnn(data, c, rep, out)[1]["val_criterion"]
    elif model == "lstm":
        import train_lstm_v3
        val = train_lstm_v3.fit_lstm(data, c, rep, out)[1]["val_criterion"]
    else:
        from run_final_model import fit_network
        basis = rc.stage_basis(data, cfg, basis_dir(cfg, scenario, rep), False)[0]
        val = fit_network(data, basis, c, int(c["training"]["seed"]) + rep)[3]["joint_val_nll_per_subject"]
    rec = dict(scenario=scenario, rep=rep, model=model, hparams=hp, val_criterion=float(val))
    out.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"[{model:5s}] {scenario} rep{rep:03d} {tag(hp)}  val={val:.5f}", flush=True)
    return rec


def basis_dir(cfg, scenario, rep):
    return rc.tuning_dir(cfg) / scenario / f"rep{rep:03d}" / "basis"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "CONFIG.yaml"))
    ap.add_argument("--models", nargs="+", choices=rc.TUNED_MODELS)
    ap.add_argument("--scenario", action="append")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--output-dir", help="override comparison.output_dir (as for run_comparison.py)")
    args = ap.parse_args()
    cfg = rc.load_comparison_config(args.config)
    if args.output_dir:
        cfg["comparison"]["output_dir"] = str(Path(args.output_dir).resolve())
    tc = cfg["comparison"]["tuning"]
    models = args.models or [m for m in cfg["comparison"]["models"] if m in rc.TUNED_MODELS]
    grid = combos(tc["grid"])
    sel = argparse.Namespace(data=None, scenario=args.scenario, rep=[int(r) for r in tc["reps"]])
    datasets = rc.dataset_jobs(cfg, sel)
    workers = args.workers or int(cfg["comparison"].get("workers", 1))
    print(f"Tuning: models={models}, {len(grid)} candidates x {len(datasets)} dataset(s), "
          f"{workers} worker(s) -> {rc.tuning_dir(cfg)}", flush=True)

    if "ours" in models:  # PACE basis once per dataset, before the parallel fits share it
        from simulate_dataset_v3 import load_dataset
        for s, r, p in datasets:
            rc.stage_basis(load_dataset(p), cfg, basis_dir(cfg, s, r), False)

    jobs = [(s, r, p, cfg, m, hp) for s, r, p in datasets for m in models for hp in grid]
    if workers > 1 and len(jobs) > 1:
        with get_context("spawn").Pool(workers) as pool:
            recs = pool.map(criterion, jobs, chunksize=1)
    else:
        recs = [criterion(j) for j in jobs]

    f = rc.tuning_dir(cfg) / "selected.json"
    selected = json.loads(f.read_text()) if f.exists() else {}
    lines = ["| Scenario | Model | " + " | ".join(tc["grid"]) + " | mean val criterion |",
             "|---" * (len(tc["grid"]) + 3) + "|"]
    for s in sorted({d[0] for d in datasets}):
        for m in models:
            rows = [r for r in recs if r["scenario"] == s and r["model"] == m]
            scores = {tag(hp): float(np.mean([r["val_criterion"] for r in rows if r["hparams"] == hp]))
                      for hp in grid}
            best = min(grid, key=lambda hp: scores[tag(hp)])
            selected.setdefault(s, {})[m] = dict(hparams=best, mean_val_criterion=scores[tag(best)],
                                                 tuning_reps=sorted({r["rep"] for r in rows}),
                                                 all_candidates=scores)
            lines.append(f"| {s} | {m} | " + " | ".join(str(best[k]) for k in tc["grid"])
                         + f" | {scores[tag(best)]:.5f} |")
    f.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved to {f}")


if __name__ == "__main__":
    main()
