"""Phase A: fdapace mean/covariance smoothing and FPCA -> estimated time basis.

Usage: python estimate_basis_phase_a_v3.py --data data/<scenario>/rep000 --output results/basis/<scenario>/rep000
Only train observations are used for fitting; DGP truth is evaluation-only.
"""
import argparse
import json
import subprocess
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def orthonormal_columns(F, weights, tol=1e-7):
    """Weighted Gram-Schmidt; preserve first direction, reject near-collinearity."""
    cols = []
    for j in range(F.shape[1]):
        v = F[:, j].copy()
        original = np.sqrt(np.dot(weights, v*v))
        for q in cols:
            v -= q * np.dot(weights, q*v)
        norm = np.sqrt(max(0.0, np.dot(weights, v*v)))
        if norm <= tol * max(original, 1e-12):
            return None
        cols.append(v/norm)
    return np.column_stack(cols)


def subspace_error(P, Q, weights):
    """Frobenius distance of projectors in quadrature-weighted Euclidean space."""
    sw = np.sqrt(weights)
    A, B = sw[:, None]*P, sw[:, None]*Q
    return float(np.linalg.norm(A@A.T - B@B.T, ord='fro'))


def run_fdapace(ids, times, outcomes, grid, args, out):
    from scipy.interpolate import interp1d, RegularGridInterpolator
    if shutil.which(args.rscript) is None:
        raise RuntimeError('Rscript not found; install R or specify --rscript')
    rdir = out / 'fdapace_raw'
    rdir.mkdir(parents=True, exist_ok=True)
    source = rdir / 'train_observations.csv'
    pd.DataFrame({'subject_id': ids, 'time': times, 'y': outcomes}).to_csv(source, index=False)
    subprocess.run([args.rscript, str(Path(args.r_script).resolve()), str(source.resolve()),
                    str(rdir.resolve()), str(args.grid_size), args.mean_bw_method,
                    args.cov_bw_method], check=True)
    frame = pd.read_csv(rdir / 'basis.csv')
    rg = frame['time'].to_numpy()
    raw = frame[['pooled_mean','phi1']].to_numpy()
    Graw = pd.read_csv(rdir / 'covariance.csv', header=None).to_numpy()
    eigenvalues = pd.read_csv(rdir / 'eigenvalues.csv')['eigenvalue'].to_numpy()
    meta = pd.read_csv(rdir / 'metadata.csv').iloc[0]
    if len(rg)<2 or not np.all(np.diff(rg)>0) or Graw.shape != (len(rg),len(rg)):
        raise ValueError('Invalid fdapace grid or covariance shape')
    if not all(np.isfinite(a).all() for a in (rg,raw,Graw,eigenvalues)):
        raise ValueError('Nonfinite fdapace output')
    if len(eigenvalues)<1 or eigenvalues[0]<=1e-9:
        raise ValueError('fdapace returned no positive leading eigenvalue')
    gap = max(0., rg[0]-grid[0], grid[-1]-rg[-1])
    if gap > args.max_extrapolation:
        raise ValueError(f'R grid endpoint gap {gap:g} exceeds --max-extrapolation')
    values = interp1d(rg, raw, axis=0, bounds_error=False, fill_value='extrapolate')(grid)
    points = np.stack(np.meshgrid(grid,grid,indexing='ij'),axis=-1)
    G = RegularGridInterpolator((rg,rg),Graw,bounds_error=False,fill_value=None)(points)
    G = (G+G.T)/2
    extra = {'r_grid_range': [float(rg[0]),float(rg[-1])], 'max_endpoint_extrapolation': float(gap),
             'fdapace_sigma2': float(meta['sigma2']), 'fdapace_version': str(meta['fdapace_version'])}
    return values[:,0], G, values[:,1:], eigenvalues, float(meta['bw_mu']), float(meta['bw_cov']), extra


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--dgp-config', default='config_v3.yaml', help='Only used to evaluate true basis')
    parser.add_argument('--grid-size', type=int, default=101)
    parser.add_argument('--rank-tol', type=float, default=1e-7,
                        help='minimum relative residual norm of mean vs first eigenfunction')
    parser.add_argument('--mean-bw-method', choices=['Default','GCV'], default='Default')
    parser.add_argument('--cov-bw-method', choices=['Default','GCV'], default='Default')
    parser.add_argument('--basis-construction', choices=['mean_plus_phi1'], default='mean_plus_phi1')
    parser.add_argument('--rscript', default='Rscript')
    parser.add_argument('--r-script', default=str(Path(__file__).with_name('estimate_basis_fdapace_v3.R')))
    parser.add_argument('--max-extrapolation', type=float, default=0.01)
    args = parser.parse_args()
    if not 0 < args.rank_tol < 1:
        parser.error('rank-tol must be in (0,1)')
    if args.max_extrapolation < 0:
        parser.error('max-extrapolation must be nonnegative')
    if args.grid_size < 10:
        parser.error('grid-size must be >=10')

    # Adapt to the actual existing project loader; no test or val observations are used.
    from simulate_dataset_v3 import load_dataset
    from model.basis import basis_matrix
    data = load_dataset(args.data)
    sc = data['meta/scenario']
    ids = np.asarray(data['train/obs_subject'], dtype=int)
    times = np.asarray(data['train/obs_t'], dtype=float)
    outcomes = np.asarray(data['train/obs_y'], dtype=float)
    n_subjects = len(data['train/m'])
    if not (len(ids) == len(times) == len(outcomes)) or len(times) == 0:
        raise ValueError('Invalid training observations')
    if not (np.isfinite(times).all() and np.isfinite(outcomes).all()):
        raise ValueError('Nonfinite training data')
    if np.any((times < 0) | (times > 1)):
        raise ValueError('Time must be normalized to [0,1]')

    grid = np.linspace(0., 1., args.grid_size)
    weights = np.full(args.grid_size, 1. / (args.grid_size - 1))
    weights[[0, -1]] *= 0.5  # trapezoid quadrature weights
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    # Remove stale success artifacts before a rerun.
    for name in ('estimated_basis.npz', 'basis_grid.csv', 'metrics.json', 'phase_a_diagnostics.png'):
        (out/name).unlink(missing_ok=True)
    sw = np.sqrt(weights)
    counts = np.unique(ids, return_counts=True)[1]
    n_pairs = int(np.sum(counts * (counts-1)))
    mu, G, phi, eigenvalues, mean_bw, cov_bw, extra = run_fdapace(
        ids, times, outcomes, grid, args, out
    )

    # Keep the requested span; do not substitute a different estimator.
    norm_mu = np.sqrt(np.dot(weights, mu**2))
    norm_phi = np.sqrt(np.dot(weights, phi[:,0]**2))
    if min(norm_mu, norm_phi) <= 1e-12:
        angle = None
    else:
        cosine = np.clip(abs(np.dot(weights, mu*phi[:,0]))/(norm_mu*norm_phi), 0, 1)
        angle = float(np.degrees(np.arccos(cosine)))
    psi_hat = orthonormal_columns(np.column_stack((mu, phi[:,0])), weights, tol=args.rank_tol)
    method = 'pooled_mean_plus_phi1'
    if psi_hat is None or angle is None:
        failure = dict(status='rank_deficient', basis_method=method,
                       mean_phi1_angle_degrees=angle, mean_bandwidth=mean_bw,
                       cov_bandwidth=cov_bw, fallback_used=False, **extra)
        (out/'metrics.json').write_text(json.dumps(failure, indent=2))
        raise RuntimeError('Mean + phi1 is rank deficient; see metrics.json')
    # Sign convention for reproducible output, not a claim of matching true coordinates.
    for j in range(2):
        idx = int(np.argmax(np.abs(psi_hat[:, j])))
        if psi_hat[idx, j] < 0:
            psi_hat[:, j] *= -1

    import yaml
    with open(args.dgp_config, encoding='utf-8') as f:
        dgp_cfg = yaml.safe_load(f)
    psi_true = basis_matrix(grid, sc['basis'], dgp_cfg.get('basis_params', {}))
    Q_true = orthonormal_columns(psi_true, weights)
    err = subspace_error(Q_true, psi_hat, weights)
    mu_true = psi_true @ data['truth/a']
    G_true = psi_true @ (data['truth/W'] + data['truth/D']) @ psi_true.T
    mean_rmse = float(np.sqrt(np.dot(weights, (mu-mu_true)**2)))
    cov_rmse = float(np.sqrt(np.sum(np.outer(weights, weights)*(G-G_true)**2)))
    # diagnostic: singular values of overlap = cos(principal angles)
    overlap = (sw[:, None]*Q_true).T @ (sw[:, None]*psi_hat)
    cos_angles = np.clip(np.linalg.svd(overlap, compute_uv=False), 0, 1)
    results = {
        'status': 'ok', 'method': 'fdapace_phase_A_v3',
        'scenario': sc['name'], 'rep': int(data['meta/rep']),
        'mean_phi1_angle_degrees': angle, 'near_collinear': bool(angle < np.degrees(np.arcsin(0.08))),
        'fallback_used': False, 'mean_function_rmse': mean_rmse, 'covariance_kernel_rmse': cov_rmse, 'basis_method': method,
        'backend': 'fdapace', 'mean_bw_method': args.mean_bw_method, 'cov_bw_method': args.cov_bw_method,
        'basis_construction_requested': args.basis_construction, **extra,
        'n_train_subjects': int(n_subjects), 'n_train_observations': int(len(times)),
        'n_offdiagonal_ordered_pairs': n_pairs,
        'grid_size': args.grid_size, 'mean_bandwidth': mean_bw,
        'cov_bandwidth': cov_bw, 'rank_tolerance': args.rank_tol,
        'leading_eigenvalues': eigenvalues[:5].tolist(),
        'basis_subspace_frobenius_error': err,
        'principal_angles_degrees': np.degrees(np.arccos(cos_angles)).tolist(),
        'truth_used_only_for_evaluation': True,
    }
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'time': grid, 'pooled_mean': mu,
                  'phi1': phi[:, 0], 'true_mean': mu_true,
                  'estimated_basis_1': psi_hat[:, 0],
                  'estimated_basis_2': psi_hat[:, 1],
                  'true_basis_1': psi_true[:, 0],
                  'true_basis_2': psi_true[:, 1]}).to_csv(out/'basis_grid.csv', index=False)
    np.savez_compressed(out/'estimated_basis.npz', grid=grid, psi=psi_hat,
                        pooled_mean=mu, covariance=G, eigenvalues=eigenvalues,
                        phi1=phi[:,0], true_mean=mu_true, true_covariance=G_true)
    with open(out/'metrics.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(grid, mu, label='Estimated pooled mean')
    axes[0].plot(grid, mu_true, '--', label='True pooled mean')
    axes[0].set_title('Pooled mean'); axes[0].legend()
    im = axes[1].imshow(G, origin='lower', extent=[0,1,0,1], aspect='auto')
    axes[1].set_title('Estimated covariance G(s,t)')
    fig.colorbar(im, ax=axes[1])
    axes[2].plot(grid, psi_hat[:, 0], label='Estimated basis 1')
    axes[2].plot(grid, psi_hat[:, 1], label='Estimated basis 2')
    axes[2].set_title('Orthonormal estimated basis'); axes[2].legend()
    for ax in axes:
        ax.set_xlabel('Normalized time')
    fig.tight_layout()
    fig.savefig(out/'phase_a_diagnostics.png', dpi=180)
    plt.close(fig)
    print(json.dumps(results, indent=2))
    print(f'Saved to {out}')

if __name__ == '__main__':
    main()
