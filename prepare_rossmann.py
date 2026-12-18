"""Convert rossmann_real_datasets into the data_v3 folder layout.

  rossmann_real_datasets/real_{subjects,observations}_seed{k}.csv
    -> data_rossmann/rossmann/rep{k:03d}/{subjects,observations,test_targets}.csv, meta.json

Real data have no latent trajectories, so test_targets.csv holds the OBSERVED test
outcome y at every (test subject, target time) where a visit exists and NaN elsewhere;
scoring then uses only observed pairs. Targets = the common time grid in the data.
No simulation truth (truth_G.csv, a, W, D, sigma2) is written.

Usage  python prepare_rossmann.py [--src rossmann_real_datasets] [--out data_rossmann]
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def convert(subj_path, obs_path, folder, seed, full_path=None):
    subj, obs = pd.read_csv(subj_path), pd.read_csv(obs_path)
    for s, g in subj.groupby("split"):
        assert (np.sort(g["subject"].to_numpy()) == np.arange(len(g))).all(), f"{s}: subject ids not 0..n-1"
        m = obs[obs.split == s].groupby("subject").size().reindex(g["subject"], fill_value=0).to_numpy()
        assert (m == g["m"].to_numpy()).all(), f"{s}: m does not match observation counts"
    assert obs["t"].between(0, 1).all() and np.isfinite(obs["y"]).all()
    assert not obs.duplicated(["split", "subject", "t"]).any()

    targets = np.sort(obs["t"].unique())
    test = subj[subj.split == "test"].sort_values("subject")
    nt = len(test)
    Y = np.full((nt, len(targets)), np.nan)
    to = obs[obs.split == "test"]
    if full_path is not None:  # score against every real test outcome, not only the sparse visits
        full = pd.read_csv(full_path)
        chk = to.merge(full, on=["split", "subject", "t"], how="left", suffixes=("", "_full"))
        assert np.allclose(chk["y"], chk["y_full"]), "full test file does not match the sparse test visits"
        to = full
    j = np.searchsorted(targets, to["t"].to_numpy())
    assert np.array_equal(targets[j], to["t"].to_numpy())
    Y[to["subject"].to_numpy(), j] = to["y"].to_numpy()

    folder.mkdir(parents=True, exist_ok=True)
    kw = dict(index=False, float_format="%.17g")
    subj.to_csv(folder / "subjects.csv", **kw)
    obs.to_csv(folder / "observations.csv", **kw)
    pd.DataFrame({"subject": np.repeat(np.arange(nt), len(targets)), "t": np.tile(targets, nt),
                  "X_true": Y.ravel(), "mean_true": np.nan}).to_csv(folder / "test_targets.csv", **kw)
    meta = dict(scenario=dict(name="rossmann", real_data=True, source_seed=seed), rep=seed,
                targets=targets.tolist(), real_data=True,
                note="X_true = observed test y (NaN where unobserved); no simulation truth")
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    n = subj.split.value_counts().to_dict()
    print(f"seed{seed} -> {folder}  subjects {n}  targets {len(targets)}  "
          f"observed test pairs {int(np.isfinite(Y).sum())}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(HERE / "rossmann_real_datasets"))
    ap.add_argument("--out", default=str(HERE / "data_rossmann"))
    ap.add_argument("--scenario", default="rossmann")
    a = ap.parse_args()
    src = Path(a.src)
    seeds = sorted(int(re.search(r"seed(\d+)", p.name).group(1)) for p in src.glob("real_subjects_seed*.csv"))
    for k in seeds:
        convert(src / f"real_subjects_seed{k}.csv", src / f"real_observations_seed{k}.csv",
                Path(a.out) / a.scenario / f"rep{k:03d}", k,
                full_path=src / "real_y_test_full.csv")  # same test stores in every seed


if __name__ == "__main__":
    main()
