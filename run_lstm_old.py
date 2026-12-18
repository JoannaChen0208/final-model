"""Run the model comparison on the earlier basis-* datasets.

Data:    data_v3_old (linear / plateau / relapse), DGP code simulate_dataset_v3old.py
Output:  results_compare_old/<scenario>/repXXX/<model>, then <output>/summary is rebuilt
         from every metrics.json. Settings come from CONFIG.yaml (comparison, training,
         network, covariance, prediction), exactly as for run_comparison.py.
Models with an existing metrics.json are skipped unless --overwrite.

  python run_lstm_old.py --models lmm nn lmmnn lstm ours --scenario N500_basis-linear \
      --scenario N500_basis-plateau --scenario N500_basis-relapse --overwrite --workers 1
"""
import argparse
import sys
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# The current simulate_dataset_v3 no longer loads f0 / D of the basis-* data. Use the old
# module instead (top level, so that spawned workers do the same).
import simulate_dataset_v3old
sys.modules["simulate_dataset_v3"] = simulate_dataset_v3old

import run_comparison as rc


def rebuild_summary(root):
    """Run summary.py on `root` instead of results_compare."""
    src = (HERE / "summary.py").read_text(encoding="utf-8")
    line = 'ROOT = Path("results_compare")'
    if src.count(line) != 1:
        raise RuntimeError("summary.py changed: ROOT line not found")
    exec(compile(src.replace(line, f"ROOT = Path({str(root)!r})"), "summary.py", "exec"),
         {"__name__": "__main__"})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=rc.MODELS, default=["lstm"])
    ap.add_argument("--scenario", action="append")
    ap.add_argument("--rep", action="append", type=int)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--output-dir", default=str(HERE / "results_compare_old"))
    ap.add_argument("--no-summary", action="store_true")
    args = ap.parse_args()
    args.data = None
    cfg = rc.load_comparison_config(HERE / "CONFIG.yaml")
    cfg["data"].update(root=str(HERE / "data_v3_old"), scenarios="all",
                       dgp_config=str(HERE / "config_v3_old.yaml"))
    root = Path(args.output_dir).resolve()
    cfg["comparison"]["output_dir"] = str(root)
    jobs = [(s, r, p, cfg, args.models, args.overwrite) for s, r, p in rc.dataset_jobs(cfg, args)]
    print(f"Models {args.models} on {len(jobs)} dataset(s), {args.workers} worker(s) -> {root}", flush=True)
    if args.workers > 1:
        with get_context("spawn").Pool(args.workers) as pool:
            for _ in pool.imap_unordered(rc.run_dataset, jobs, chunksize=1):
                pass
    else:
        for j in jobs:
            rc.run_dataset(j)
    if not args.no_summary:
        rebuild_summary(root)


if __name__ == "__main__":
    main()
