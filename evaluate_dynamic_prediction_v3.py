"""Shared latent-trajectory evaluation for both simulation stages."""
import numpy as np

SETTINGS = {'cold': None, 'warm_025': .25, 'warm_050': .5}

def posterior_mean(f, D, sigma2, P, y):
    if len(y) == 0:
        return np.zeros_like(f)
    V = P @ D @ P.T + sigma2 * np.eye(len(y))
    return D @ P.T @ np.linalg.solve(V, y - P @ f)

def evaluate_predictions(data, basis, fixed, D, sigma2):
    """basis: callable times -> (n_times,L); fixed: (n_test,L)."""
    fixed, D = np.asarray(fixed,float), np.asarray(D,float)
    sigma2 = float(sigma2)
    targets = np.asarray(data['test/targets'],float)
    truth = np.asarray(data['test/X_target'],float)
    n = len(data['test/x'])
    ids = np.asarray(data['test/obs_subject'],int)
    times = np.asarray(data['test/obs_t'],float)
    y = np.asarray(data['test/obs_y'],float)
    if fixed.ndim != 2 or fixed.shape[0] != n or D.shape != (fixed.shape[1],)*2 or truth.shape != (n,len(targets)):
        raise ValueError('Inconsistent test or parameter dimensions')
    if not all(np.isfinite(v).all() for v in (fixed,D,truth,times,y,targets)) or not np.isfinite(sigma2) or sigma2 <= 0:
        raise ValueError('Invalid numerical inputs')
    if not np.allclose(D,D.T) or np.linalg.eigvalsh(D).min() < -1e-9:
        raise ValueError('D must be positive semidefinite')
    if np.any((ids<0)|(ids>=n)) or not np.array_equal(np.bincount(ids,minlength=n),data['test/m']):
        raise ValueError('Invalid observation IDs/counts')
    order = np.argsort(ids,kind='stable')
    groups = np.split(order,np.cumsum(np.bincount(ids,minlength=n))[:-1])
    Pobs, Pt = basis(times), basis(targets)
    result = {}
    for name, cutoff in SETTINGS.items():
        mask = np.ones(len(targets),bool) if cutoff is None else targets>cutoff
        pred = fixed @ Pt[mask].T
        counts = np.zeros(n,int)
        if cutoff is not None:
            for i, ix in enumerate(groups):
                ix = ix[times[ix]<=cutoff]
                counts[i] = len(ix)
                bhat = posterior_mean(fixed[i],D,sigma2,Pobs[ix],y[ix])
                pred[i] += Pt[mask] @ bhat
        err = (pred-truth[:,mask])**2
        result[name] = dict(prediction=pred, targets=targets[mask], subject_mse=err.mean(axis=1), mse=float(err.mean()), n_subjects=n, n_targets=int(mask.sum()), n_pairs=int(err.size), n_zero_history=int((counts==0).sum()), mean_history=float(counts.mean()))
    return result

def compare_to_oracle(result, oracle):
    rows = []
    for name, r in result.items():
        o = oracle[name]
        if not np.array_equal(r['targets'],o['targets']) or r['prediction'].shape != o['prediction'].shape:
            raise ValueError('Oracle and method targets differ')
        delta = r['subject_mse'] - o['subject_mse']
        rows.append(dict(setting=name, **{k:r[k] for k in ('mse','n_subjects','n_targets','n_pairs','n_zero_history','mean_history')}, oracle_mse=o['mse'], excess_mse=float(delta.mean()), paired_mc_se=float(delta.std(ddof=1)/np.sqrt(len(delta))) if len(delta)>1 else None))
    return rows
