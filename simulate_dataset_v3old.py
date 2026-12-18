"""Simulation V3: sparse longitudinal DGP, independent test cohort."""
from __future__ import annotations
import argparse
import json
import os
import time
from functools import lru_cache
import numpy as np
import yaml
from model.basis import basis_matrix


def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg["L"] != 2 or cfg["p"] < 5:
        raise ValueError("Require L=2 and p>=5")
    if min(cfg["sample_sizes"]) < 2 or cfg["n_test"] < 1 or cfg["val_frac"] <= 0:
        raise ValueError("Invalid cohort sizes")
    D = np.asarray(cfg["D"], float)
    if D.shape != (2, 2) or not np.allclose(D, D.T) or np.min(np.linalg.eigvalsh(D)) <= 0 or cfg["sigma2"] <= 0:
        raise ValueError("Invalid covariance")
    if not np.array_equal(cfg["test_design"]["targets"], np.linspace(0, 1, 17)):
        raise ValueError("Expected 17 fixed targets")
    if not set(cfg["factors"]["basis"]) <= {"linear", "plateau", "relapse"}:
        raise ValueError("Unknown V3 basis")
    return cfg


def f0_fun(x, sc=None):
    x = np.asarray(x)
    return np.column_stack((2*np.sin(np.pi*x[:,0]*x[:,1])+2*(x[:,2]-.5)**2,
                            -1.5-1.2*(x[:,3]-.5)-.8*np.sin(2*np.pi*x[:,4])))


@lru_cache(maxsize=1)
def population_moments():
    # Deterministic Gauss-Legendre integration for the x1*x2 term.
    z, w = np.polynomial.legendre.leggauss(80)
    z, w = (z+1)/2, w/2
    g = 2*np.sin(np.pi*z[:,None]*z[None,:])
    weights = w[:,None]*w[None,:]
    eg = np.sum(weights*g)
    vg = np.sum(weights*(g-eg)**2)
    a = np.array([eg+1/6, -1.5])
    # Var(2*(U-.5)^2)=1/45; second coordinate terms independent.
    W = np.diag([vg+1/45, 1.2**2/12+.8**2/2])
    return a, W


def build_scenarios(cfg):
    a, W = population_moments()
    return [dict(name=f"N{n}_basis-{b}", index=i, n_train=n, basis=b,
                 f0="nonlinear_v3", a=a.tolist(), W=W.tolist(), D=cfg["D"], sigma2=cfg["sigma2"])
            for i,(n,b) in enumerate((n,b) for n in cfg["sample_sizes"] for b in cfg["factors"]["basis"])]


def true_basis(sc, cfg, t):
    return basis_matrix(t, sc["basis"], cfg.get("basis_params", {}))


def D_matrix(sc):
    return np.asarray(sc["D"], float)


def simulate_dataset(sc, rep, cfg):
    D = D_matrix(sc)
    sigma = np.sqrt(sc["sigma2"])
    tv = cfg["train_visits"]
    n_train = sc["n_train"]
    sizes = dict(train=n_train, val=max(1, round(n_train*cfg["val_frac"])), test=cfg["n_test"])
    key = (rep,) if cfg["common_random_numbers"] else (sc["index"], rep)
    streams = np.random.SeedSequence(cfg["seed"], spawn_key=key).spawn(3)
    out = {}
    offset = 0
    for (split,n), stream in zip(sizes.items(), streams):
        rx, rb, rm, rt, re = [np.random.default_rng(s) for s in stream.spawn(5)]
        x = rx.uniform(0, 1, (n,cfg["p"]))
        f0 = f0_fun(x)
        b = rb.standard_normal((n,2)) @ np.linalg.cholesky(D).T
        m = np.minimum(tv["m_min"]+rm.poisson(tv["poisson_lambda"],n),tv["m_max"])
        ids = np.repeat(np.arange(n),m)
        t = rt.uniform(tv["t_low"],tv["t_high"],len(ids))
        eps = re.normal(0,sigma,len(ids))
        order = np.lexsort((t,ids))
        ids,t,eps = ids[order],t[order],eps[order]
        P = true_basis(sc,cfg,t)
        y = np.einsum("ij,ij->i",P,(f0+b)[ids])+eps
        for k,v in dict(x=x,m=m,obs_subject=ids,obs_t=t,obs_y=y,orig_index=np.arange(offset,offset+n)).items():
            out[f"{split}/{k}"] = v
        offset += n
        if split == "test" or cfg["save_train_truth"]:
            out[f"{split}/f0"],out[f"{split}/b"] = f0,b
        if split == "train":
            out["diag/train_cond_Gamma"] = np.array([np.inf if mi<2 else np.linalg.cond(pi.T@pi) for mi,pi in zip(m,np.split(P,np.cumsum(m)[:-1]))])
        if split == "test":
            targets = np.asarray(cfg["test_design"]["targets"],float)
            Pt = true_basis(sc,cfg,targets)
            out["test/targets"] = targets
            out["test/X_target"] = (f0+b)@Pt.T
            out["test/mean_target"] = f0@Pt.T
            if cfg["test_design"].get("save_target_y",False):
                out["test/Y_target"] = out["test/X_target"]+re.normal(0,sigma,(n,len(targets)))
            if cfg["save_test_grid"]:
                Pg = true_basis(sc,cfg,np.linspace(0,1,cfg["truth_grid_size"]))
                out["test/X_grid"] = (f0+b)@Pg.T
                out["test/mean_grid"] = f0@Pg.T
    a,W = population_moments()
    Pg = true_basis(sc,cfg,np.linspace(0,1,cfg["truth_grid_size"]))
    out.update({"truth/a":a,"truth/W":W,"truth/D":D,"truth/sigma2":np.array(sc["sigma2"]),
                "truth/G_grid":Pg@(W+D)@Pg.T,"meta/scenario":json.dumps(sc),"meta/rep":np.array(rep)})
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
#   subjects.csv      one row per subject: split, subject, m, x1..xp, f0_1, f0_2, b_1, b_2, cond_Gamma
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
        if f"{s}/f0" in d:
            df["f0_1"], df["f0_2"] = d[f"{s}/f0"][:, 0], d[f"{s}/f0"][:, 1]
            df["b_1"], df["b_2"] = d[f"{s}/b"][:, 0], d[f"{s}/b"][:, 1]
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
    meta = {"scenario": json.loads(sc) if isinstance(sc, str) else sc, "rep": int(d["meta/rep"]),
            "a": d["truth/a"].tolist(), "W": d["truth/W"].tolist(), "D": d["truth/D"].tolist(), "sigma2": float(d["truth/sigma2"]),
            "targets": tg.tolist(), "truth_grid_size": int(d["truth/G_grid"].shape[0])}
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
        if "f0_1" in S and S["f0_1"].notna().all():
            d[f"{s}/f0"] = S[["f0_1", "f0_2"]].to_numpy()
            d[f"{s}/b"] = S[["b_1", "b_2"]].to_numpy()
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
    # Simulation truth is optional: real data (prepare_rossmann.py) carry none, and the
    # pipelines skip truth-based estimation metrics when "truth/D" is absent.
    if os.path.exists(j("truth_G.csv")):
        d["truth/G_grid"] = np.loadtxt(j("truth_G.csv"), delimiter=",")
    if "D" in meta:
        d["truth/a"] = np.asarray(meta["a"])
        d["truth/W"] = np.asarray(meta["W"])
        d["truth/D"] = np.asarray(meta["D"])
        d["truth/sigma2"] = np.array(meta["sigma2"])
    d["meta/scenario"] = meta["scenario"]
    d["meta/rep"] = np.array(meta["rep"])
    return d


def run_checks(cfg):
    for sc in build_scenarios(cfg):
        d = simulate_dataset(sc,0,cfg)
        d2 = simulate_dataset(sc,0,cfg)
        assert all(np.array_equal(d[k],d2[k]) for k in d)
        assert len(d["train/x"]) == sc["n_train"]
        assert len(d["test/x"]) == cfg["n_test"]
        assert len(d["val/x"]) == max(1,round(sc["n_train"]*cfg["val_frac"]))
        for s in ("train","val","test"):
            m=d[f"{s}/m"]; ids=d[f"{s}/obs_subject"]; t=d[f"{s}/obs_t"]
            assert np.all((m>=1)&(m<=6))
            assert np.array_equal(np.bincount(ids,minlength=len(m)),m)
            assert np.all((t>=0)&(t<=1))
            assert np.all((d[f"{s}/x"]>=0)&(d[f"{s}/x"]<=1))
        assert d["test/X_target"].shape == (cfg["n_test"],17)
        assert np.allclose(d["test/X_target"],(d["test/f0"]+d["test/b"])@true_basis(sc,cfg,d["test/targets"]).T)
        print(sc["name"], "OK", [len(d[f"{s}/x"]) for s in ("train","val","test")])
    print("Population mean and covariance:", population_moments())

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