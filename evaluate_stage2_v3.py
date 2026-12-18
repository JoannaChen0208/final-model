"""Stage 2C: evaluate saved full-estimation models against the true oracle."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from simulate_dataset_v3 import load_dataset, load_config, true_basis
from model.basis import basis_matrix
from evaluate_dynamic_prediction_v3 import evaluate_predictions, compare_to_oracle

METHODS = ('parametric_true', 'parametric_linear', 'pace_default', 'pace_gcv')


def load_model(folder, method, sc, rep, data, cfg):
    folder = Path(folder)
    meta = json.loads((folder / 'metrics.json').read_text())
    is_pace = method.startswith('pace_')
    fit = method if is_pace else (sc['basis'] if method == 'parametric_true' else 'linear')
    expected = dict(scenario=sc['name'], rep=rep, fit_basis=fit,
                    dgp_basis_for_evaluation=sc['basis'], n_train=sc['n_train'],
                    n_test=len(data['test/x']))
    allowed = (('lmmnnDyn_pace_val_refit_v3', 'lmmnnDyn_pace_joint_estimation_v3')
               if is_pace else ('lmmnnDyn_val_refit_v3', 'lmmnnDyn_joint_estimation_v3'))
    if meta.get('method') not in allowed:
        raise ValueError(f"{folder}: method: expected one of {allowed}, got {meta.get('method')}")
    if is_pace:
        expected['bw_method'] = 'Default' if method == 'pace_default' else 'GCV'
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f'{folder}: {key}: expected {value}, got {meta.get(key)}')
    if is_pace:
        with np.load(folder / 'estimated_basis.npz', allow_pickle=False) as z:
            grid, psi = z['grid'], z['psi']
        if (grid.ndim != 1 or len(grid) < 2 or psi.shape != (len(grid), 2)
                or not np.isfinite(grid).all() or not np.isfinite(psi).all()
                or not np.all(np.diff(grid) > 0) or abs(grid[0]) > 1e-10
                or abs(grid[-1]-1) > 1e-10 or np.linalg.matrix_rank(psi) != 2):
            raise ValueError(f'Invalid saved PACE basis: {folder}')
        def basis(t):
            t = np.asarray(t, float)
            if np.any((t < 0) | (t > 1)):
                raise ValueError('Times outside [0,1]')
            return np.column_stack([np.interp(t, grid, psi[:, j]) for j in range(2)])
    else:
        def basis(t):
            return basis_matrix(t, fit, cfg['basis_params'])
    fhat = np.load(folder / 'test_fhat.npy', allow_pickle=False)
    D = np.asarray(meta['estimated_D'], float)
    sigma2 = float(meta['estimated_sigma2'])
    targets = np.asarray(data['test/targets'])
    saved_t = np.load(folder / 'test_cold_times.npy', allow_pickle=False)
    saved_pred = np.load(folder / 'test_cold_pred.npy', allow_pickle=False)
    cold = fhat @ basis(targets).T
    if (not np.array_equal(saved_t, targets) or saved_pred.shape != cold.shape
            or not np.allclose(saved_pred, cold, rtol=1e-7, atol=1e-8)):
        raise ValueError(f'Saved cold prediction inconsistent with coefficients/basis: {folder}')
    return basis, fhat, D, sigma2, meta


def run(args):
    data = load_dataset(args.data)
    cfg = load_config(args.dgp_config)
    sc, rep = data['meta/scenario'], int(data['meta/rep'])
    name = sc['name']
    true = lambda t: true_basis(sc, cfg, t)
    oracle = evaluate_predictions(data, true, data['test/f0'], data['truth/D'], data['truth/sigma2'])
    rows, diagnostics, arrays = [], {}, {}
    root = Path(args.stage2_root)
    cache = {}
    for method in METHODS:
        source = 'parametric_true' if method == 'parametric_linear' and sc['basis'] == 'linear' else method
        folder = root / source / name / f'rep{rep:03d}'
        if source not in cache:
            basis, fhat, D, sigma2, meta = load_model(folder, source, sc, rep, data, cfg)
            result = evaluate_predictions(data, basis, fhat, D, sigma2)
            if not np.isclose(result['cold']['mse'], float(meta['test_cold_latent_rmse'])**2, rtol=1e-7, atol=1e-8):
                raise ValueError(f'Cold MSE differs from training metrics: {folder}')
            cache[source] = (result, meta)
        result, meta = cache[source]
        diagnostics[method] = dict(model_path=str(folder), reused_model=source != method,
            **{k:meta[k] for k in ('method','fit_basis','best_epoch','estimated_D','estimated_sigma2','test_nll_per_subject','test_fixed_trajectory_rmse','random_effect_kernel_rmse')})
        for row in compare_to_oracle(result, oracle):
            rows.append(dict(scenario=name, rep=rep, n_train=sc['n_train'], true_basis=sc['basis'], method=method, **row))
        for setting, r in result.items():
            arrays[f'{method}__{setting}'] = r['prediction']
    for setting, r in oracle.items():
        arrays[f'oracle__{setting}'] = r['prediction']
        arrays[f'targets__{setting}'] = r['targets']
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'prediction_metrics.csv', index=False)
    (out / 'metrics.json').write_text(json.dumps(dict(stage='stage2_full_estimation', scenario=name, rep=rep,
        methods=diagnostics, prediction=rows), indent=2, allow_nan=False))
    if args.save_predictions:
        np.savez_compressed(out / 'predictions.npz', **arrays)
    print('Oracle MSE:')
    print(pd.Series({k:v['mse'] for k,v in oracle.items()}).to_string())
    for metric in ('mse','excess_mse'):
        print('\n'+metric.upper())
        print(df.pivot(index='method', columns='setting', values=metric).reindex(METHODS).to_string())
    print(f'Saved to {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--stage2-root', default='results_v3/stage2')
    p.add_argument('--dgp-config', default='config_v3.yaml')
    p.add_argument('--output', required=True)
    p.add_argument('--save-predictions', action='store_true')
    run(p.parse_args())
