
from pathlib import Path
import json
import pandas as pd

ROOT = Path("results_compare")
OUT = ROOT / "summary"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = ["lmm", "nn", "lmmnn", "lstm", "ours"]

records = []

# Read every existing metrics.json
for path in sorted(ROOT.glob("N*_basis-*/rep*/**/metrics.json")):
    with open(path, "r", encoding="utf-8") as f:
        r = json.load(f)

    model = r["model"]
    if model not in MODELS:
        continue

    row = {
        "scenario": r["scenario"],
        "rep": r["rep"],
        "model": model
    }

    # Prediction
    for p in r.get("prediction", []):
        if "rmse" in p:
            row[f"rmse_{p['setting']}"] = p["rmse"]

    # Estimation
    for k, v in r.get("estimation", {}).items():
        if isinstance(v, (int, float)):
            row[k] = v

    # Total runtime
    row["total_wall_seconds"] = (
        r.get("timing", {}).get("total_wall_seconds")
    )

    records.append(row)

if not records:
    raise RuntimeError("No metrics.json files found.")

df = pd.DataFrame(records)

# Prevent duplicated scenario/rep/model combinations
df = df.drop_duplicates(
    subset=["scenario", "rep", "model"]
)

# Save per-replication results
df = df.sort_values(["scenario", "rep", "model"])
df.to_csv(OUT / "per_rep.csv", index=False)

# Summary: Mean, SD, SE
metric_cols = [
    c for c in df.select_dtypes(include="number").columns
    if c != "rep"
]

summary = (
    df.groupby(["scenario", "model"])[metric_cols]
      .agg(["mean", "std", "sem"])
)

summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in summary.columns
]

summary = summary.reset_index()

counts = (
    df.groupby(["scenario", "model"])
      .size()
      .rename("n_reps")
      .reset_index()
)

summary = summary.merge(
    counts, on=["scenario", "model"]
)

summary.to_csv(
    OUT / "summary_all_scenarios.csv",
    index=False
)

# Human-readable Mean (SD) tables
groups = {
    "prediction": [
        "rmse_cold",
        "rmse_warm_025",
        "rmse_warm_050"
    ],
    "estimation": [
        "f0_traj_rmse",
        "kernel_rmse",
        "D_proj_error",
        "sigma2_abs_error"
    ],
    "runtime": [
        "total_wall_seconds"
    ]
}

def mean_sd(x):
    if x.notna().sum() == 0:
        return "N/A"
    if x.notna().sum() == 1:
        return f"{x.mean():.3f} (N/A)"
    return f"{x.mean():.3f} ({x.std():.3f})"

for name, cols in groups.items():
    available = [c for c in cols if c in df.columns]

    table = (
        df.groupby(["scenario", "model"])[available]
          .agg(mean_sd)
          .reset_index()
    )

    table.to_csv(
        OUT / f"table_{name}.csv",
        index=False
    )

# Check replication completeness
check = (
    df.groupby(["scenario", "model"])
      .size()
      .unstack(fill_value=0)
      .reindex(columns=MODELS, fill_value=0)
)

print("\nReplication counts:")
print(check.to_string())

print("\nSaved summaries to:", OUT)
