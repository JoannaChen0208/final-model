"""Compare the predictions of all models with real_y_test_full.csv at every time point.

Run first  python prepare_rossmann.py
           python run_comparison.py --config CONFIG_rossmann.yaml
Usage      python compare_rossmann_full.py
Outputs    <comparison.output_dir>/full_test/
  pointwise_comparison.csv  rep, setting, subject, t, y_true, one prediction column per model
  rmse_by_rep.csv           rep, setting, model, n, rmse, mae, bias
  rmse_overall.csv          setting, model: mean and sd over reps
  rmse_by_time.csv          setting, t, model: mean and sd over reps
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
cfg = yaml.safe_load((HERE / "CONFIG_rossmann.yaml").read_text(encoding="utf-8"))["comparison"]
ROOT, MODELS = HERE / cfg["output_dir"], cfg["models"]
OUT = ROOT / "full_test"

full = pd.read_csv(HERE / "rossmann_real_datasets" / "real_y_test_full.csv")
n_test = full.subject.nunique()
reps = sorted(int(p.name[3:]) for p in (HERE / "data_rossmann" / "rossmann").glob("rep[0-9][0-9][0-9]"))
frames = []
for rep, model in ((r, m) for r in reps for m in MODELS):
    with np.load(ROOT / "rossmann" / f"rep{rep:03d}" / model / "predictions.npz") as z:
        for name in sorted(k[:-len("__prediction")] for k in z.files if k.endswith("__prediction")):
            pred, targets = z[f"{name}__prediction"], z[f"{name}__targets"]
            if len(pred) != n_test:
                raise SystemExit(f"rep{rep:03d} {model}: {len(pred)} test subjects, expected {n_test}; "
                                 "these are results from another split, rerun run_comparison.py")
            d = full[full.t > targets[0] - 1e-9]  # warm_c only predicts t > c
            j = np.abs(d.t.to_numpy()[:, None] - targets).argmin(1)
            assert np.allclose(targets[j], d.t)
            frames.append(pd.DataFrame(dict(rep=rep, setting=name, model=model, subject=d.subject, t=d.t, y_true=d.y,
                                            y_pred=pred[d.subject.to_numpy(), j])))
long = pd.concat(frames, ignore_index=True)
long["error"] = long.y_pred - long.y_true


def metrics(keys):
    return long.groupby(keys).error.agg(n="size", rmse=lambda e: np.sqrt((e ** 2).mean()),
                                        mae=lambda e: e.abs().mean(), bias="mean").reset_index()


def over_reps(df, keys):
    g = df.groupby(keys)
    out = g[["rmse", "mae", "bias"]].mean().add_suffix("_mean").join(g[["rmse", "mae", "bias"]].std().add_suffix("_sd"))
    out.insert(0, "n_reps", g.size())
    return out.reset_index()


OUT.mkdir(parents=True, exist_ok=True)
wide = long.pivot(index=["rep", "setting", "subject", "t", "y_true"], columns="model", values="y_pred")[MODELS]
wide.reset_index().to_csv(OUT / "pointwise_comparison.csv", index=False)
by_rep = metrics(["rep", "setting", "model"])
overall = over_reps(by_rep, ["setting", "model"])
by_time = over_reps(metrics(["rep", "setting", "t", "model"]), ["setting", "t", "model"])
by_rep.to_csv(OUT / "rmse_by_rep.csv", index=False)
by_time.to_csv(OUT / "rmse_by_time.csv", index=False)
overall.to_csv(OUT / "rmse_overall.csv", index=False)
for m in ("rmse", "mae"):
    print(f"\n{m.upper()} overall, mean (sd) over {len(reps)} reps")
    cell = overall[f"{m}_mean"].map("{:.3f}".format) + " (" + overall[f"{m}_sd"].map("{:.3f}".format) + ")"
    print(overall.assign(cell=cell).pivot(index="model", columns="setting", values="cell").loc[MODELS].to_string())
for s, g in by_time.groupby("setting"):
    print(f"\nRMSE by time (mean over reps): {s}")
    print(g.pivot(index="t", columns="model", values="rmse_mean")[MODELS].round(3).to_string())
print(f"\nSaved to {OUT}")
