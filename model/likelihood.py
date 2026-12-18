"""Exact subject-level Gaussian NLL with known covariance components.

Unlike coefficient reduction, this works even when a subject has one visit.
"""
import torch


def oracle_nll(batch, predicted_coefficients, D, sigma2):
    """Return sum of subject NLLs (without m_i log(2pi)/2) and subject count.

    Shapes: predicted_coefficients (B,L); psi_i (m_i,L); y_i (m_i,).
    Uses Cholesky solves rather than forming inverse covariance matrices.
    """
    if predicted_coefficients.ndim != 2:
        raise ValueError('predicted_coefficients must have shape (B,L)')
    if D.shape != (predicted_coefficients.shape[1],) * 2:
        raise ValueError('D and network output dimensions disagree')
    total = predicted_coefficients.new_zeros(())
    for i, (psi, y) in enumerate(zip(batch['psi'], batch['y'])):
        psi = psi.to(dtype=predicted_coefficients.dtype, device=predicted_coefficients.device)
        y = y.to(dtype=predicted_coefficients.dtype, device=predicted_coefficients.device)
        residual = y - psi @ predicted_coefficients[i]
        V = psi @ D @ psi.T + sigma2 * torch.eye(len(y), dtype=y.dtype, device=y.device)
        chol = torch.linalg.cholesky(V)
        alpha = torch.cholesky_solve(residual[:, None], chol).squeeze(-1)
        quadratic = residual @ alpha
        logdet = 2 * torch.log(torch.diagonal(chol)).sum()
        total = total + 0.5 * (quadratic + logdet)
    return total, predicted_coefficients.shape[0]


def joint_nll(batch, predicted_coefficients, covariance_model):
    """Gaussian marginal NLL with learnable covariance parameters.

    Parameters
    ----------
    batch:
        A batch produced by the existing LongitudinalDataset loader.
    predicted_coefficients:
        Tensor of shape (batch_size, 2).
    covariance_model:
        LearnableCovariance module.

    Returns
    -------
    loss_sum:
        Sum of subject-level Gaussian NLL values.
    n_subjects:
        Number of subjects in this batch.
    """
    D, sigma2 = covariance_model()

    # Reuse the Step 2 likelihood implementation.
    # D and sigma2 must NOT be detached here.
    loss_sum, n_subjects = oracle_nll(
        batch,
        predicted_coefficients,
        D,
        sigma2,
    )

    return loss_sum, n_subjects
