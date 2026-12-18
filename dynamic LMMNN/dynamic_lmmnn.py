from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from lmmnn.utils import generate_data, get_cov_mat


def design(t, k):
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    return np.stack([t ** j for j in range(k)], axis=-1)


def update_blup(t_history, residual_history, D, sig2e):
    """Gaussian conditional mean/covariance for one patient's random effects."""
    D = np.asarray(D, dtype=np.float64)
    k = D.shape[0]
    if len(t_history) == 0:
        return np.zeros(k), D.copy()
    Z = design(t_history, k)
    r = np.asarray(residual_history, dtype=np.float64).reshape(-1)
    V = Z @ D @ Z.T + float(sig2e) * np.eye(len(r))
    a = np.linalg.solve(V, r)
    b = D @ Z.T @ a
    C = D - D @ Z.T @ np.linalg.solve(V, Z @ D)
    return b, (C + C.T) / 2


def evaluate_sequential(frame, fixed_predictions, D, sig2e):
    """Each test patient starts with no outcomes; each observation is predicted before being revealed."""
    frame = frame.copy()
    frame['fixed_pred'] = np.asarray(fixed_predictions).reshape(-1)
    out = []
    for patient, g in frame.groupby('z0', sort=False):
        g = g.sort_values(['t', '_row'], kind='stable')
        times, residuals = [], []
        for step, (_, r) in enumerate(g.iterrows()):
            b, C = update_blup(times, residuals, D, sig2e)
            z = design([r['t']], len(b))[0]
            fixed = float(r['fixed_pred'])
            pred = fixed + z @ b
            pred_sd = np.sqrt(max(0.0, z @ C @ z + sig2e))
            out.append(dict(patient_id=int(patient), step=step, t=float(r['t']),
                            y=float(r['y']), population_pred=fixed,
                            dynamic_pred=float(pred), pred_sd=float(pred_sd),
                            random_intercept=float(b[0]),
                            n_history=len(times)))
            # Update ONLY AFTER scoring the current observation.
            times.append(float(r['t']))
            residuals.append(float(r['y']) - fixed)
    return pd.DataFrame(out)


def summarize_predictions(pred):
    rows = []
    for name, subset in [('all', pred), ('cold_start', pred[pred.step == 0]),
                         ('after_first', pred[pred.step >= 1]),
                         ('after_second', pred[pred.step >= 2])]:
        if subset.empty:
            continue
        for method, column in [('population', 'population_pred'), ('dynamic', 'dynamic_pred')]:
            rows.append(dict(window=name, method=method, n=len(subset),
                             rmse=float(np.sqrt(mean_squared_error(subset.y, subset[column]))),
                             mae=float(mean_absolute_error(subset.y, subset[column]))))
    return pd.DataFrame(rows)


def pad_groups(df, x_cols):
    """All visits for a patient remain together; pad to the largest cluster."""
    groups = [g.sort_values(['t', '_row'], kind='stable') for _, g in df.groupby('z0', sort=False)]
    m = max(len(g) for g in groups)
    n = len(groups)
    X = np.zeros((n, m, len(x_cols)), np.float32)
    Y = np.zeros((n, m, 1), np.float32)
    T = np.zeros((n, m), np.float32)
    M = np.zeros((n, m), np.float32)
    for i, g in enumerate(groups):
        length = len(g)
        X[i, :length] = g[x_cols].to_numpy(dtype=np.float32)
        Y[i, :length, 0] = g['y'].to_numpy(dtype=np.float32)
        T[i, :length] = g['t'].to_numpy(dtype=np.float32)
        M[i, :length] = 1
    return X, Y, T, M


def fit_model(train, valid, x_cols, args, n_coeff):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.seed)

    class MixedNN(tf.keras.Model):
        def __init__(self):
            super().__init__()
            self.hidden = []
            for width, dropout in zip(args.neurons, args.dropouts + [0.] * len(args.neurons)):
                self.hidden.append(
                    tf.keras.layers.Dense(
                        width,
                        activation=args.activation,
                        kernel_regularizer=tf.keras.regularizers.L2(
                            getattr(args, 'l2_lambda', 0.0)
                        )
                    )
                )
                if dropout > 0:
                    self.hidden.append(tf.keras.layers.Dropout(dropout))
            self.final = tf.keras.layers.Dense(
                1,
                kernel_regularizer=tf.keras.regularizers.L2(
                    getattr(args, 'l2_lambda', 0.0)
                )
            )
            # Lower-triangular covariance parameterization guarantees SPD.
            self.raw_L = self.add_weight(name='random_cholesky', shape=(n_coeff, n_coeff),
                                         initializer=tf.keras.initializers.Identity(gain=0.5), trainable=True)
            self.raw_noise = self.add_weight(name='raw_residual_variance', shape=(),
                                             initializer=tf.keras.initializers.Constant(0.5), trainable=True)

        def call(self, X, training=False):
            h = X
            for layer in self.hidden:
                h = layer(h, training=training)
            return self.final(h)

        def components(self):
            lower = tf.linalg.band_part(self.raw_L, -1, 0)
            diag = tf.nn.softplus(tf.linalg.diag_part(lower)) + 1e-4
            L = tf.linalg.set_diag(lower, diag)
            D = L @ tf.transpose(L)
            sig2e = tf.nn.softplus(self.raw_noise) + 1e-4
            return D, sig2e

        def nll(self, X, Y, T, M, training=False):
            fixed = self(X, training=training)
            residual = (Y - fixed) * M[..., None]
            Z = tf.stack([T ** k for k in range(n_coeff)], axis=-1) * M[..., None]
            D, sig2e = self.components()
            V = Z @ D @ tf.transpose(Z, perm=[0, 2, 1])
            # Padded positions have variance 1, residual 0, logdet contribution 0.
            V += tf.linalg.diag(sig2e * M + (1. - M))
            chol = tf.linalg.cholesky(V)
            alpha = tf.linalg.cholesky_solve(chol, residual)
            quadratic = tf.reduce_sum(residual * alpha, axis=[1, 2])
            logdet = 2. * tf.reduce_sum(tf.math.log(tf.linalg.diag_part(chol)), axis=1)
            count = tf.reduce_sum(M, axis=1)
            loss = 0.5 * (count * np.log(2 * np.pi) + logdet + quadratic)
            return tf.reduce_sum(loss) / tf.reduce_sum(count)

    model = MixedNN()
    arrays_tr = tuple(tf.convert_to_tensor(a) for a in pad_groups(train, x_cols))
    arrays_va = tuple(tf.convert_to_tensor(a) for a in pad_groups(valid, x_cols))
    weight_decay = float(getattr(args, 'weight_decay', 0.0))
    if weight_decay > 0:
        # Decoupled weight decay (as torch AdamW) on the Dense kernels only: biases and the
        # covariance parameters are excluded, as in the comparison's other networks.
        optimizer = tf.keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=weight_decay)
        optimizer.exclude_from_weight_decay(var_names=['bias', 'random_cholesky', 'raw_residual_variance'])
    else:
        optimizer = tf.keras.optimizers.Adam(args.lr)
    n = arrays_tr[0].shape[0]
    best, best_weights, wait = np.inf, None, 0
    for epoch in range(args.epochs):
        order = np.random.default_rng(args.seed + epoch).permutation(n)
        losses = []
        for inds in np.array_split(order, max(1, int(np.ceil(n / args.batch_patients)))):
            batch = [tf.gather(a, inds) for a in arrays_tr]
            with tf.GradientTape() as tape:
                nll_loss = model.nll(*batch, training=True)

                reg_loss = (
                    tf.add_n(model.losses)
                    if model.losses
                    else tf.constant(0.0, dtype=nll_loss.dtype)
                )

                loss = nll_loss + reg_loss
            grads = tape.gradient(loss, model.trainable_variables)
            if any(g is None for g in grads):
                raise RuntimeError('A trainable parameter has no gradient.')
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            losses.append(float(loss.numpy()))
        val = float(model.nll(*arrays_va, training=False).numpy())
        if val < best - 1e-5:
            best, best_weights, wait = val, model.get_weights(), 0
        else:
            wait += 1
        if epoch == 0 or (epoch + 1) % args.log_every == 0:
            print(f'epoch={epoch+1:4d} train_nll={np.mean(losses):.4f} valid_nll={val:.4f}', flush=True)
        if wait >= args.patience:
            break
    model.set_weights(best_weights)
    D, sig2e = model.components()
    return model, D.numpy().astype(float), float(sig2e.numpy()), epoch + 1, best


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--conf', default='conf_files/conf_random_slopes.yaml')
    p.add_argument('--out-dir', default='dynamic_results')
    p.add_argument('--n-patients', type=int, default=300,
                   help='Number of patients, replaces q in the original DGP for a quick experiment.')
    p.add_argument('--n-observations', type=int, default=3000,
                   help='Total observations N in the original DGP.')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--batch-patients', type=int, default=16)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--neurons', type=int, nargs='+', default=None)
    p.add_argument('--activation', default=None)
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        D = np.array([[.3, .09], [.09, .3]])
        b, C = update_blup([], [], D, 1.)
        assert np.allclose(b, 0) and np.allclose(C, D)
        b, C = update_blup([0.], [2.], D, 1.)
        assert np.allclose(b, D[:, 0] * 2 / 1.3)
        assert np.linalg.eigvalsh(C).min() > 0
        frame = pd.DataFrame({'z0':[1,1,1], 't':[0.,.5,1.], 'y':[2.,2.,2.], '_row':[0,1,2]})
        result = evaluate_sequential(frame, [0.,0.,0.], D, 1.)
        assert result.iloc[0].dynamic_pred == 0
        assert result.iloc[1].n_history == 1
        assert result.iloc[2].n_history == 2
        print('Sequential BLUP self-test passed.')
        return
    if args.n_patients < 3 or args.n_observations < args.n_patients:
        p.error('Require at least 3 patients and N >= number of patients.')
    with open(args.conf, encoding='utf-8') as f:
        conf = yaml.safe_load(f)
    if conf['mode'] != 'slopes':
        p.error('Only mode=slopes is supported.')
    sig2bs = [float(v[0]) for v in conf['sig2b_list']]
    rhos = [float(v[0]) for v in (conf.get('rho_list') or [])]
    est_cors = conf.get('estimated_cors') or []
    args.neurons = args.neurons or conf['n_neurons']
    args.dropouts = list(conf.get('dropout') or [])
    args.activation = args.activation or conf['activation']
    np.random.seed(args.seed)
    # EXACT original upstream DGP: no reimplementation or altered formulas.
    X_tr, X_te, y_tr, y_te, x_cols, _, _ = generate_data(
        'slopes', [args.n_patients], float(conf['sig2e_list'][0]), sig2bs,
        [], None, args.n_observations, rhos, 0.0, conf)
    # Rejoin the original observation-level split before patient-level splitting.
    X_all = pd.concat([X_tr, X_te]).sort_index()
    y_all = pd.concat([y_tr, y_te]).sort_index()
    full = X_all.copy()
    full['y'] = y_all
    full['_row'] = np.arange(len(full))
    ids = full['z0'].unique()
    train_ids, test_ids = train_test_split(ids, test_size=0.2, random_state=args.seed)
    train_ids, valid_ids = train_test_split(train_ids, test_size=0.15, random_state=args.seed)
    train = full[full.z0.isin(train_ids)].copy()
    valid = full[full.z0.isin(valid_ids)].copy()
    test = full[full.z0.isin(test_ids)].copy()
    print(f'Original DGP: {len(full)} observations, {len(ids)} nonempty patients; '
          f'train/valid/test patients={len(train_ids)}/{len(valid_ids)}/{len(test_ids)}', flush=True)
    model, D_hat, sig2e_hat, epochs, best = fit_model(train, valid, x_cols, args, len(sig2bs))
    fixed = model.predict(test[x_cols].to_numpy(dtype=np.float32), verbose=0).reshape(-1)
    pred = evaluate_sequential(test, fixed, D_hat, sig2e_hat)
    metrics = summarize_predictions(pred)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out / 'predictions.csv', index=False)
    metrics.to_csv(out / 'metrics.csv', index=False)
    np.save(out / 'D_est.npy', D_hat)
    model.save_weights(str(out / 'model.weights.h5'))
    info = {'seed': args.seed, 'n_observations': len(full), 'n_patients': len(ids),
            'x_cols': x_cols, 'D_true': get_cov_mat(sig2bs, rhos, est_cors).tolist(),
            'D_est': D_hat.tolist(), 'sig2e_true': float(conf['sig2e_list'][0]),
            'sig2e_est': sig2e_hat, 'epochs': epochs, 'best_validation_nll': best,
            'caveat': 'future X are assumed observed/known at prediction time'}
    (out / 'run_info.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print('\nTrue D:\n', np.asarray(info['D_true']))
    print('Estimated D:\n', D_hat)
    print('True/estimated residual variance:', info['sig2e_true'], sig2e_hat)
    print('\nSequential prediction:\n', metrics.to_string(index=False))
    print('\nSaved to:', out.resolve())


if __name__ == '__main__':
    main()
