"""Nonlinear longitudinal DGP: covariate-dependent sigmoid + Gaussian bump.

Preserves V3 train/val/test structure, irregular visits, NPZ/CSV formats.
No time basis is used to generate Y. Requires p >= 10.
"""
from __future__ import annotations
import argparse
import json
import os
import time
import numpy as np
import yaml


def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg["p"] < 10:
        raise ValueError("Nonlinear DGP requires p >= 10")
    if min(cfg["sample_sizes"]) < 2 or cfg["n_test"] < 1 or cfg["val_frac"] <= 0:
        raise ValueError("Invalid cohort sizes")
    if cfg["sigma2"] <= 0:
        raise ValueError("sigma2 must be positive")
    if cfg.get("random_intercept_var", 0.3) < 0:
        raise ValueError("random_intercept_var must be nonnegative")
    if not np.allclose(cfg["test_design"]["targets"], np.linspace(0, 1, 17)):
        raise ValueError("Expected 17 fixed targets")
    return cfg


def nonlinear_mean(x, t):
    """Broadcastable x (...,p), t (...,); output (...,).

    All x in [0,1]. The first 10 x's control curve shape.
    """
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    alpha = 0.5 + 0.6*x[..., 0] + 0.4*x[..., 1]**2
    A = 1.0 + 0.8*x[..., 2] + 0.5*x[..., 3]*x[..., 4]
    k = 6.0 + 5.0*x[..., 5]
    c = 0.3 + 0.3*x[..., 6]
    B = 0.5 + 0.8*x[..., 7]*x[..., 8]
    mu = 0.35 + 0.3*x[..., 9]
    w = 0.12
    sigmoid = A / (1.0 + np.exp(-k*(t-c)))
    bump = B * np.exp(-0.5*((t-mu)/w)**2)
    return alpha + sigmoid + bump


def mean_grid(x, times):
    """Return mean curves with shape (n_subjects, n_times)."""
    return nonlinear_mean(x[:, None, :], np.asarray(times)[None, :])


def population_truth(cfg):
    """Deterministic Monte Carlo approximation of marginal covariance kernel.

    Cov(g(X,s)+u, g(X,t)+u), X~Uniform[0,1]^p, Var(u)=tau2.
    This is not the old basis-coefficient covariance D.
    """
    grid = np.linspace(0, 1, cfg["truth_grid_size"])
    rng = np.random.default_rng(20261215)
    n_mc = int(cfg.get("truth_mc_samples", 20000))
    # Only the first ten x's influence the population mean.
    x_mc = rng.uniform(0, 1, size=(n_mc, 10))
    curves = mean_grid(x_mc, grid)
    centered = curves - curves.mean(axis=0, keepdims=True)
    kernel = centered.T @ centered / n_mc
    kernel += float(cfg.get("random_intercept_var", 0.3))
    return grid, kernel


def true_basis(sc, cfg, t):
    """True time basis of the older basis-* scenarios; the nonlinear DGP has none."""
    if "basis" not in sc:
        raise ValueError(f"Scenario {sc.get('name')} has no true time basis")
    from model.basis import basis_matrix
    return basis_matrix(t, sc["basis"], cfg.get("basis_params", {}))


def build_scenarios(cfg):
    # One nonlinear mechanism per sample size. The legacy factors.basis is
    # deliberately ignored: this DGP has no true time basis.
    return [dict(name=f"N{n}_nonlinear", index=i, n_train=n,
                 f0="sigmoid_gaussian_bump", random_effect="random_intercept",
                 random_intercept_var=float(cfg.get("random_intercept_var", 0.3)),
                 sigma2=float(cfg["sigma2"]))
            for i, n in enumerate(cfg["sample_sizes"])]


def simulate_dataset(sc, rep, cfg):
    sigma = np.sqrt(sc["sigma2"])
    tau = np.sqrt(sc["random_intercept_var"])
    tv = cfg["train_visits"]
    n_train = sc["n_train"]
    sizes = dict(train=n_train,
                 val=max(1, round(n_train*cfg["val_frac"])),
                 test=cfg["n_test"])
    key = (rep,) if cfg["common_random_numbers"] else (sc["index"], rep)
    streams = np.random.SeedSequence(cfg["seed"], spawn_key=key).spawn(3)
    out = {}
    offset = 0
    for (split, n), stream in zip(sizes.items(), streams):
        rx, rb, rm, rt, re = [np.random.default_rng(s) for s in stream.spawn(5)]
        x = rx.uniform(0, 1, (n, cfg["p"]))
        u = rb.normal(0, tau, n)
        m = np.minimum(tv["m_min"] + rm.poisson(tv["poisson_lambda"], n),
                       tv["m_max"])
        ids = np.repeat(np.arange(n), m)
        t = rt.uniform(tv["t_low"], tv["t_high"], len(ids))
        eps = re.normal(0, sigma, len(ids))
        order = np.lexsort((t, ids))
        ids, t, eps = ids[order], t[order], eps[order]
        y = nonlinear_mean(x[ids], t) + u[ids] + eps
        for k, v in dict(x=x, m=m, obs_subject=ids, obs_t=t, obs_y=y,
                         orig_index=np.arange(offset, offset+n)).items():
            out[f"{split}/{k}"] = v
        offset += n
        if split == "test" or cfg["save_train_truth"]:
            out[f"{split}/u"] = u
        if split == "test":
            targets = np.asarray(cfg["test_design"]["targets"], float)
            mean_target = mean_grid(x, targets)
            out["test/targets"] = targets
            out["test/mean_target"] = mean_target
            out["test/X_target"] = mean_target + u[:, None]
            if cfg["test_design"].get("save_target_y", False):
                out["test/Y_target"] = out["test/X_target"] + re.normal(
                    0, sigma, (n, len(targets)))
            if cfg["save_test_grid"]:
                grid = np.linspace(0, 1, cfg["truth_grid_size"])
                out["test/mean_grid"] = mean_grid(x, grid)
                out["test/X_grid"] = out["test/mean_grid"] + u[:, None]
    _, kernel = population_truth(cfg)
    out.update({"truth/G_grid": kernel,
                "truth/sigma2": np.array(sc["sigma2"]),
                "truth/random_intercept_var": np.array(sc["random_intercept_var"]),
                "meta/scenario": json.dumps(sc), "meta/rep": np.array(rep)})
    return out

def dataset_path(cfg: dict, sc: dict, rep: int) -> str:
    """npz: data/<scenario>/rep000.npz ; csv: data/<scenario>/rep000/ (a folder of tables)."""
    stem = os.path.join(cfg["output_dir"], sc["name"], f"rep{rep:03d}")
    return stem + ".npz" if cfg.get("save_format", "npz") == "npz" else stem


def save_dataset(data: dict, path: str, fmt: str = "npz") -> None:
    if fmt == "npz":
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # npz keys cannot contain '/', store with '__'
        np.savez_compressed(path, **{k.replace("/", "__"): v for k, v in data.items()})
    elif fmt == "csv":
        save_csv(data, path)
    else:
        raise ValueError(f"unknown save_format {fmt}")


def load_dataset(path: str) -> dict:
    """Load either format into the same dict layout returned by simulate_dataset()."""
    if os.path.isdir(path):
        return load_csv(path)
    with np.load(path, allow_pickle=False) as z:
        d = {k.replace("__", "/"): z[k] for k in z.files}
    d["meta/scenario"] = json.loads(str(d["meta/scenario"]))
    return d


# ---------------- CSV ----------------
# rep000/
#   subjects.csv      one row per subject: split, subject, m, x1..xp, u_true (when truth saved)
#   observations.csv  one row per observed visit: split, subject, t, y
#                     (test rows contain all observed visits; filter by cutoff at evaluation)
#   test_targets.csv  one row per test subject x target: subject, t, X_true, mean_true, Y
#   test_grid.csv     (only if save_test_grid) test subject x grid point: subject, t, X_true, mean_true
#   truth_G.csv       G x G population covariance (no header) on np.linspace(0, 1, truth_grid_size)
#   meta.json         scenario, rep, a, D, sigma2, targets

_FLOAT_FMT = "%.17g"   # lossless round trip for float64


def save_csv(d: dict, folder: str) -> None:
    import pandas as pd
    os.makedirs(folder, exist_ok=True)
    splits = [s for s in ("train", "val", "test") if f"{s}/x" in d]
    p = d["train/x"].shape[1]

    subj_frames, obs_frames = [], []
    for s in splits:
        n = len(d[f"{s}/m"])
        df = pd.DataFrame(d[f"{s}/x"], columns=[f"x{k + 1}" for k in range(p)])
        df.insert(0, "m", d[f"{s}/m"])
        df.insert(0, "subject", np.arange(n))
        df.insert(0, "split", s)
        if f"{s}/u" in d:
            df["u_true"] = d[f"{s}/u"]
        if s == "train" and "diag/train_cond_Gamma" in d:
            df["cond_Gamma"] = d["diag/train_cond_Gamma"]
        if f"{s}/orig_index" in d:
            df["orig_index"] = d[f"{s}/orig_index"]
        subj_frames.append(df)
        obs_frames.append(pd.DataFrame({"split": s, "subject": d[f"{s}/obs_subject"],
                                        "t": d[f"{s}/obs_t"], "y": d[f"{s}/obs_y"]}))
    kw = dict(index=False, float_format=_FLOAT_FMT)
    pd.concat(subj_frames).to_csv(os.path.join(folder, "subjects.csv"), **kw)
    pd.concat(obs_frames).to_csv(os.path.join(folder, "observations.csv"), **kw)

    nt, tg = len(d["test/m"]), d["test/targets"]
    grid = np.linspace(0.0, 1.0, d["truth/G_grid"].shape[0])
    tt = pd.DataFrame({"subject": np.repeat(np.arange(nt), len(tg)), "t": np.tile(tg, nt),
                       "X_true": d["test/X_target"].ravel(), "mean_true": d["test/mean_target"].ravel()})
    if "test/Y_target" in d:
        tt["Y"] = d["test/Y_target"].ravel()
    tt.to_csv(os.path.join(folder, "test_targets.csv"), **kw)
    if "test/X_grid" in d:
        pd.DataFrame({"subject": np.repeat(np.arange(nt), len(grid)), "t": np.tile(grid, nt),
                      "X_true": d["test/X_grid"].ravel(), "mean_true": d["test/mean_grid"].ravel()}
                     ).to_csv(os.path.join(folder, "test_grid.csv"), **kw)

    np.savetxt(os.path.join(folder, "truth_G.csv"), d["truth/G_grid"], delimiter=",", fmt=_FLOAT_FMT)

    sc = d["meta/scenario"]
    meta = {"scenario": json.loads(sc) if isinstance(sc, str) else sc,
            "rep": int(d["meta/rep"]),
            "sigma2": float(d["truth/sigma2"]),
            "random_intercept_var": float(d["truth/random_intercept_var"]),
            "targets": tg.tolist(),
            "truth_grid_size": int(d["truth/G_grid"].shape[0])}
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def load_csv(folder: str) -> dict:
    import pandas as pd
    j = lambda name: os.path.join(folder, name)
    subj, obs = pd.read_csv(j("subjects.csv"), float_precision="round_trip"), pd.read_csv(j("observations.csv"), float_precision="round_trip")
    with open(j("meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    xcols = [c for c in subj.columns if c.startswith("x") and c[1:].isdigit()]
    d: dict = {}
    for s in subj["split"].unique():
        S = subj[subj["split"] == s].sort_values("subject")
        O = obs[obs["split"] == s]
        d[f"{s}/x"] = S[xcols].to_numpy()
        d[f"{s}/m"] = S["m"].to_numpy()
        d[f"{s}/obs_subject"] = O["subject"].to_numpy()
        d[f"{s}/obs_t"] = O["t"].to_numpy()
        d[f"{s}/obs_y"] = O["y"].to_numpy()
        if "u_true" in S and S["u_true"].notna().all():
            d[f"{s}/u"] = S["u_true"].to_numpy()
        if "orig_index" in S and S["orig_index"].notna().all():
            d[f"{s}/orig_index"] = S["orig_index"].to_numpy().astype(int)
        if s == "train" and "cond_Gamma" in S:
            d["diag/train_cond_Gamma"] = S["cond_Gamma"].to_numpy()

    tg = np.asarray(meta["targets"])
    tt = pd.read_csv(j("test_targets.csv"), float_precision="round_trip")
    nt = len(d["test/m"])
    d["test/targets"] = tg
    d["test/X_target"] = tt["X_true"].to_numpy().reshape(nt, len(tg))
    d["test/mean_target"] = tt["mean_true"].to_numpy().reshape(nt, len(tg))
    if "Y" in tt:
        d["test/Y_target"] = tt["Y"].to_numpy().reshape(nt, len(tg))
    if os.path.exists(j("test_grid.csv")):
        G = int(meta["truth_grid_size"])
        tgd = pd.read_csv(j("test_grid.csv"), float_precision="round_trip")
        d["test/X_grid"] = tgd["X_true"].to_numpy().reshape(nt, G)
        d["test/mean_grid"] = tgd["mean_true"].to_numpy().reshape(nt, G)
    # No basis-coordinate D exists in this DGP; truth/G_grid is the marginal kernel.
    if os.path.exists(j("truth_G.csv")):
        d["truth/G_grid"] = np.loadtxt(j("truth_G.csv"), delimiter=",")
    if "sigma2" in meta:
        d["truth/sigma2"] = np.array(meta["sigma2"])
    if "random_intercept_var" in meta:
        d["truth/random_intercept_var"] = np.array(meta["random_intercept_var"])
    d["meta/scenario"] = meta["scenario"]
    d["meta/rep"] = np.array(meta["rep"])
    return d


def run_checks(cfg):
    for sc in build_scenarios(cfg):
        d = simulate_dataset(sc, 0, cfg)
        d2 = simulate_dataset(sc, 0, cfg)
        assert all(np.array_equal(d[k], d2[k]) for k in d)
        assert len(d["train/x"]) == sc["n_train"]
        assert len(d["test/x"]) == cfg["n_test"]
        assert len(d["val/x"]) == max(1, round(sc["n_train"]*cfg["val_frac"]))
        for split in ("train", "val", "test"):
            m = d[f"{split}/m"]
            ids = d[f"{split}/obs_subject"]
            t = d[f"{split}/obs_t"]
            assert np.all((m >= cfg["train_visits"]["m_min"]) &
                          (m <= cfg["train_visits"]["m_max"]))
            assert np.array_equal(np.bincount(ids, minlength=len(m)), m)
            assert np.all((t >= cfg["train_visits"]["t_low"]) &
                          (t <= cfg["train_visits"]["t_high"]))
            assert np.all((d[f"{split}/x"] >= 0) & (d[f"{split}/x"] <= 1))
        expected = mean_grid(d["test/x"], d["test/targets"])
        assert np.allclose(d["test/mean_target"], expected)
        assert np.allclose(d["test/X_target"], expected+d["test/u"][:,None])
        print(sc["name"], "OK", [len(d[f"{split}/x"]) for split in ("train","val","test")])
    print("Nonlinear DGP checks passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config_v3.yaml")
    ap.add_argument("--check", action="store_true", help="run sanity checks only")
    ap.add_argument("--scenario", default=None, help="generate only this scenario name")
    ap.add_argument("--rep", type=int, default=None, help="generate only this replication")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.check:
        run_checks(cfg)
        return

    scs = build_scenarios(cfg)
    if args.scenario:
        scs = [s for s in scs if s["name"] == args.scenario]
        if not scs:
            raise SystemExit(f"unknown scenario {args.scenario}")
    reps = [args.rep] if args.rep is not None else range(cfg["n_reps"])

    if args.rep is not None and not 0 <= args.rep < cfg["n_reps"]:
        ap.error("rep out of range")
    os.makedirs(cfg["output_dir"], exist_ok=True)
    with open(os.path.join(cfg["output_dir"], "scenarios.json"), "w", encoding="utf-8") as f:
        json.dump(build_scenarios(cfg), f, indent=2)

    t0, k = time.time(), 0
    for sc in scs:
        for rep in reps:
            path = dataset_path(cfg, sc, rep)
            if os.path.exists(path) and not args.overwrite:
                continue
            save_dataset(simulate_dataset(sc, rep, cfg), path, cfg.get("save_format", "npz"))
            k += 1
    print(f"wrote {k} datasets to {cfg['output_dir']}/ in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()