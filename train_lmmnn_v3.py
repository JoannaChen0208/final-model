"""Adapter for the supplied dynamic_lmmnn.py, using existing V3 datasets.

Example:
python train_lmmnn_v3.py --data data_v3/N500_basis-linear/rep000 \
    --lmmnn-dir "dynamic LMMNN" --refit-val
"""
from __future__ import annotations
import argparse
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml
from simulate_dataset_v3 import load_dataset, load_config, true_basis
from evaluate_dynamic_prediction_v3 import SETTINGS, evaluate_predictions, compare_to_oracle


def split_arrays(data, split):
    x = np.asarray(data[f"{split}/x"], float)
    ids = np.asarray(data[f"{split}/obs_subject"], int)
    t = np.asarray(data[f"{split}/obs_t"], float)
    y = np.asarray(data[f"{split}/obs_y"], float)
    m = np.asarray(data[f"{split}/m"], int)
    if (x.ndim != 2 or not len(x) or m.shape != (len(x),)
        or np.any(m < 1) or not (len(ids) == len(t) == len(y) == m.sum())
        or np.any((ids < 0) | (ids >= len(x)))
        or not np.array_equal(np.bincount(ids, minlength=len(x)), m)):
        raise ValueError(f"Invalid subject/visit arrays in {split}")
    if not all(np.isfinite(a).all() for a in (x, t, y)) or np.any((t<0)|(t>1)):
        raise ValueError(f"Invalid values in {split}")
    return x, ids, t, y, m


def features(x, ids, t, scaler):
    xm, xs, tm, ts = scaler
    return np.column_stack(((x[ids]-xm)/xs, (t-tm)/ts))


def to_frame(arrays, scaler, x_cols, offset=0):
    x, ids, t, y, _ = arrays
    frame = pd.DataFrame(features(x, ids, t, scaler), columns=x_cols)
    # Raw t remains separate: random slope uses original time units.
    frame["t"] = t
    frame["z0"] = ids + offset
    frame["y"] = y
    frame["_row"] = np.arange(len(ids))
    return frame


def design(t):
    t = np.asarray(t, float)
    return np.column_stack((np.ones(len(t)), t))


def groups_for(ids, m):
    return np.split(np.argsort(ids, kind="stable"), np.cumsum(m)[:-1])


def dynamic_results(data, fixed_grid, fixed_obs, D, sigma2, update_blup):
    x, ids, t, y, m = split_arrays(data, "test")
    targets = np.asarray(data["test/targets"], float)
    truth = np.asarray(data["test/X_target"], float)
    if (fixed_grid.shape != truth.shape or truth.shape != (len(x),len(targets))
        or fixed_obs.shape != y.shape or D.shape != (2,2)
        or not all(np.isfinite(v).all() for v in (fixed_grid,fixed_obs,D,truth))
        or not np.isfinite(sigma2) or sigma2 <= 0
        or not np.allclose(D,D.T) or np.linalg.eigvalsh(D).min() < -1e-9):
        raise ValueError("Invalid predictions or covariance")
    groups = groups_for(ids,m)
    residual = y-fixed_obs
    result = {}
    for setting, cutoff in SETTINGS.items():
        mask = np.ones(len(targets),bool) if cutoff is None else targets>cutoff
        pred = fixed_grid[:,mask].copy()
        counts = np.zeros(len(x),int)
        if cutoff is not None:
            for i, ix in enumerate(groups):
                hist = ix[t[ix]<=cutoff]
                counts[i] = len(hist)
                b, _ = update_blup(t[hist],residual[hist],D,sigma2)
                pred[i] += design(targets[mask]) @ b
        err = (pred-truth[:,mask])**2
        result[setting] = dict(prediction=pred, targets=targets[mask],
            subject_mse=err.mean(axis=1),mse=float(err.mean()),n_subjects=len(x),
            n_targets=int(mask.sum()),n_pairs=int(err.size),
            n_zero_history=int((counts==0).sum()),mean_history=float(counts.mean()))
    return result


def refit_validation(arrays, fixed_obs, D, sigma2):
    # Reuse the exact optimization from our proposed-model covariance experiment.
    from refit_covariance_v3 import optimize_covariance
    x, ids, t, y, m = arrays
    residual = y-fixed_obs
    P = design(t)
    groups = groups_for(ids,m)
    batches = []
    for k in np.unique(m):
        ix = np.stack([groups[i] for i in np.flatnonzero(m==k)])
        batches.append((P[ix],residual[ix],np.eye(k)))
    return optimize_covariance(batches,len(x),D,sigma2)


def run(a):
    cfg = load_config(a.dgp_config)
    mc = yaml.safe_load(Path(a.model_config).read_text())
    data = load_dataset(a.data)
    sc, rep = data["meta/scenario"], int(data["meta/rep"])
    out = Path(a.output) if a.output else Path(a.output_root)/sc["name"]/f"rep{rep:03d}"
    if (out/"metrics.json").exists() or (out/"model.weights.h5").exists():
        raise FileExistsError(f"Existing result: {out}; specify another --output")
    source = Path(a.lmmnn_dir).resolve()
    if not (source/"dynamic_lmmnn.py").is_file() or not (source/"lmmnn"/"utils.py").is_file():
        raise FileNotFoundError(f"Extract the supplied archive first: {source}")
    sys.path.insert(0,str(source))
    backend = importlib.import_module("dynamic_lmmnn")
    if Path(backend.__file__).resolve() != source/"dynamic_lmmnn.py":
        raise RuntimeError("Wrong dynamic_lmmnn module imported")

    tr, va = split_arrays(data,"train"), split_arrays(data,"val")
    x, _, t, _, _ = tr
    if len(x) != sc["n_train"]:
        raise ValueError("Wrong training cohort size")
    p = x.shape[1]
    xm, xs = (x.mean(0),x.std(0)) if mc.get("standardize_x",True) else (np.zeros(p),np.ones(p))
    xs = np.where(xs<1e-10,1.,xs)
    tm, ts = (0.,1.) if a.raw_time else (float(t.mean()),max(float(t.std()),1e-10))
    scaler = xm,xs,tm,ts
    x_cols = [f"X{i}" for i in range(p)]+["t_nn"]
    train = to_frame(tr,scaler,x_cols)
    valid = to_frame(va,scaler,x_cols,offset=len(x))
    net = mc["network"]
    opts = SimpleNamespace(seed=int(mc["seed"])+rep, neurons=list(net["hidden_dims"]),
        dropouts=[float(net["dropout"])]*len(net["hidden_dims"]),activation="relu",
        l2_lambda=float(mc["weight_decay"] if a.l2_lambda is None else a.l2_lambda),
        lr=float(mc["learning_rate"]),batch_patients=int(mc["batch_size"]),
        epochs=int(mc["epochs"] if a.epochs is None else a.epochs),
        patience=int(mc["patience"]),log_every=10)
    print(f"{sc['name']} rep{rep:03d} train={len(x)} val={len(va[0])} input={len(x_cols)} random_coeff=2",flush=True)
    model,D,sigma2,epochs,best = backend.fit_model(train,valid,x_cols,opts,n_coeff=2)
    D,sigma2 = np.asarray(D,float),float(sigma2)
    def predict(x, ids, t):
        z = features(x,ids,t,scaler).astype(np.float32)
        pred = np.asarray(model.predict(z,batch_size=4096,verbose=0),float).reshape(-1)
        if len(pred)!=len(t) or not np.isfinite(pred).all():
            raise ValueError("Invalid NN prediction")
        return pred
    def grid_predict(x,t):
        return predict(x,np.repeat(np.arange(len(x)),len(t)),
                       np.tile(t,len(x))).reshape(len(x),len(t))
    if not np.isfinite(best):
        raise RuntimeError("No finite validation checkpoint")
    versions = {"original":(D,sigma2)}
    diagnostics = None
    if a.refit_val:
        vpred = predict(va[0],va[1],va[2])
        Dr,sr,diagnostics = refit_validation(va,vpred,D,sigma2)
        versions["refit_val"] = (Dr,sr)
        print(f"Validation covariance NLL: {diagnostics['original_nll']:.8f} -> {diagnostics['refit_nll']:.8f}",flush=True)

    # Test observations and simulation truth used only after fitting/refit.
    te = split_arrays(data,"test")
    targets = np.asarray(data["test/targets"],float)
    fixed_grid = grid_predict(te[0],targets)
    fixed_obs = predict(te[0],te[1],te[2])
    true = lambda t: true_basis(sc,cfg,t)
    oracle = evaluate_predictions(data,true,data["test/f0"],data["truth/D"],data["truth/sigma2"])
    grid = np.linspace(0,1,int(cfg["truth_grid_size"]))
    P,Q = true(grid),design(grid)
    w = np.ones(len(grid)); w[[0,-1]] = .5
    A = np.linalg.lstsq(Q*np.sqrt(w[:,None]),P*np.sqrt(w[:,None]),rcond=None)[0]
    Dstar = A @ data["truth/D"] @ A.T
    truth_kernel = P @ data["truth/D"] @ P.T
    fixed_rmse = float(np.sqrt(np.mean((grid_predict(te[0],grid)-data["test/f0"]@P.T)**2)))
    rows,params = [],{}
    for version,(dv,sv) in versions.items():
        result = dynamic_results(data,fixed_grid,fixed_obs,dv,sv,backend.update_blup)
        rows.extend(dict(scenario=sc["name"],rep=rep,n_train=len(x),true_basis=sc["basis"],
                         method="lmmnn",version=version,history_used=r["setting"]!="cold",**r)
                    for r in compare_to_oracle(result,oracle))
        params[version] = dict(estimated_D=dv.tolist(),estimated_sigma2=sv,
            D_frobenius_error=float(np.linalg.norm(dv-Dstar)),
            random_effect_kernel_rmse=float(np.sqrt(np.mean((Q@dv@Q.T-truth_kernel)**2))),
            min_eigenvalue=float(np.linalg.eigvalsh(dv).min()))
    meta = dict(method="lmmnn",scenario=sc["name"],rep=rep,n_train=len(x),
        n_val=len(va[0]),n_test=len(te[0]),true_basis=sc["basis"],fit_random_basis="linear",
        backend=str(source/"dynamic_lmmnn.py"),training_options=vars(opts),
        training_optimizer="Adam + Keras kernel L2 (not AdamW)",epochs=epochs,
        best_validation_nll=best,validation_nll_normalizer="per observation, includes constant",
        test_fixed_trajectory_rmse=fixed_rmse,D_projected=Dstar.tolist(),
        sigma2_true=float(data["truth/sigma2"]),parameters= params,
        covariance_refit_diagnostics=diagnostics,
        scaler=dict(x_mean=xm.tolist(),x_std=xs.tolist(),time_mean=tm,time_std=ts),
        x_cols=x_cols,prediction=rows)
    out.mkdir(parents=True,exist_ok=True)
    model.save_weights(str(out/"model.weights.h5"))
    np.save(out/"test_cold_pred.npy",fixed_grid)
    np.save(out/"test_cold_times.npy",targets)
    np.save(out/"test_fixed_obs.npy",fixed_obs)
    df = pd.DataFrame(rows)
    df.to_csv(out/"prediction_metrics.csv",index=False)
    (out/"metrics.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    print(df[["version","setting","mse","oracle_mse","excess_mse"]].to_string(index=False))
    print("Saved to",out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True)
    p.add_argument("--lmmnn-dir",default="dynamic LMMNN")
    p.add_argument("--dgp-config",default="config_v3.yaml")
    p.add_argument("--model-config",default="config_model_v3.yaml")
    p.add_argument("--output-root",default="results_v3/lmmnn")
    p.add_argument("--output")
    p.add_argument("--refit-val",action="store_true",help="Also refit D and sigma2 on validation; retains original")
    p.add_argument("--raw-time",action="store_true")
    p.add_argument("--l2-lambda",type=float,help="Override Keras kernel L2 coefficient")
    p.add_argument("--epochs",type=int,help="Pilot override")
    a=p.parse_args()
    if (a.epochs is not None and a.epochs<1) or (a.l2_lambda is not None and a.l2_lambda<0):
        p.error("Invalid epoch or L2 setting")
    run(a)


if __name__=="__main__":
    main()
