# Final model: PACE basis + neural-network mixed model for dynamic prediction

This project fits a longitudinal mixed model in four stages and compares it with baseline models on simulated and real data.

1. **Time basis.** PACE (R package `fdapace`, GCV bandwidths) on the training observations. The basis is the orthonormalized pair [pooled mean, phi1].
2. **Fixed effects.** A neural network f(x), trained on the joint Gaussian marginal likelihood with early stopping on validation NLL.
3. **Covariance.** The random-effect covariance D and the error variance sigma2 are estimated by maximum likelihood on K-fold cross-fitted training residuals.
4. **Dynamic prediction.** Test subjects get a cold-start prediction (fixed effect only) and warm-start predictions (a BLUP update from their visits up to each history cutoff).

## Models compared (`run_comparison.py`)

| Key | Model |
|---|---|
| `lmm` | Linear mixed model, `lme4`: `y ~ (x1..xp) * t + (1 + t \| subject)` |
| `nn` | Neural network on (x, t) with no random effects |
| `lmmnn` | LMMNN (TensorFlow backend in `dynamic LMMNN/`) with a random intercept and slope |
| `lstm` | Recurrent baseline (GRU cell) that reads the visit history |
| `ours` | The final model described above |

All five models are scored by the same code. Prediction is scored by the RMSE against the latent test trajectories. Estimation is scored, for simulated data only, by the f0 trajectory RMSE, the kernel RMSE, the D projection error and the sigma2 error. Fit and predict times are also recorded.

## Requirements

- Python 3.10: numpy, pandas, scipy, scikit-learn, PyYAML, torch, tensorflow 2.16 / keras 3, matplotlib (see `dynamic LMMNN/requirements.txt`)
- R with the packages `fdapace` and `lme4`, and `Rscript` on the PATH

## Data

Data are not included in the repository. Generate them first:

```bash
# Nonlinear DGP -> data_v3_nonlinear/ (N500_nonlinear, N2000_nonlinear)
python simulate_dataset_v3.py --config config_v3.yaml

# Older basis-* scenarios (linear / plateau / relapse) -> data_v3/
# (CONFIG_old.yaml reads them from data_v3_old/, so rename the folder or edit data.root)
python simulate_dataset_v3old.py --config config_v3_old.yaml
```

Rossmann (real data): put `real_{subjects,observations}_seed{k}.csv` in `rossmann_real_datasets/`, then run `python prepare_rossmann.py`.

## Running

```bash
# Final model only
python run_final_model.py --config CONFIG.yaml

# Comparison of all models (nonlinear scenarios)
python run_comparison.py --config CONFIG.yaml

# Comparison on the older basis-* scenarios, e.g. one scenario, resumable
python run_comparison.py --config CONFIG_old.yaml --scenario N2000_basis-linear \
    --output-dir results_compare1 --workers 1

# Rossmann
python run_comparison.py --config CONFIG_rossmann.yaml
python compare_rossmann_full.py
```

- Runs are resumable. A model whose `metrics.json` already exists is skipped unless you pass `--overwrite`.
- Results go to `<output_dir>/<scenario>/repXXX/<model>/`. A summary (`per_rep.csv`, `summary_by_scenario.csv`, `report.md`) is written to `<output_dir>/summary/`. That summary covers only the datasets of the current run.
- Hyperparameter tuning (`tune_hyperparams.py`) is optional. It is used only when `comparison.tuning.use: true`.
- For fair timing comparisons, use `--workers 1`.

## Files

| File | Role |
|---|---|
| `CONFIG.yaml`, `CONFIG_old.yaml`, `CONFIG_rossmann.yaml` | Pipeline / comparison settings |
| `config_v3.yaml`, `config_v3_old.yaml` | Simulation (DGP) settings |
| `run_final_model.py` | Final model pipeline |
| `run_comparison.py` | Model comparison driver |
| `estimate_basis_phase_a_v3.py`, `estimate_basis_fdapace_v3.R` | PACE basis (stage 1) |
| `estimated_basis_phase_b.py`, `model/` | Dataset, network, covariance, likelihood, GRU model |
| `refit_covariance_v3.py` | ML estimation of D and sigma2 |
| `evaluate_dynamic_prediction_v3.py`, `evaluate_stage2_v3.py` | BLUP dynamic prediction and evaluation |
| `fit_lmm_final.R`, `train_lmm_v3.R` | LMM baseline |
| `train_nn_only_v3.py`, `train_lmmnn_v3.py`, `train_lstm_v3.py` | Baselines |
| `dynamic LMMNN/` | LMMNN backend (based on Simchoni & Rosset's LMMNN) |
| `tune_hyperparams.py`, `summary.py` | Tuning and summary helpers |
