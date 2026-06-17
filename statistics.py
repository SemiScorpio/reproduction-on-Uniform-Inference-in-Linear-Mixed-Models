"""
Test statistics for linear mixed model inference.

Computes four test statistics:
- PSCR: Profile Score Confidence Region (score using ML with profiled beta)
- RSCR: Restricted Score Confidence Region (score using REML)
- LRT:  Likelihood Ratio Test statistic
- WLD:  Wald statistic

All statistics are evaluated at the true parameter psi for simulation purposes.
"""

import numpy as np
from scipy.linalg import solve
import statsmodels.api as sm
import warnings

from core import (compute_score_and_info, compute_reml_score_and_info,
                  compute_profile_score_and_info, compute_loglik,
                  compute_beta_hat, compute_sigma_and_derivs)


def compute_all_statistics(psi_true, Y, X, Z_info, model_type, n1, n2, reml_fit=True):
    """
    Compute PSCR, RSCR, LRT, WLD test statistics at true psi.

    Parameters
    ----------
    psi_true : array (r,)
        True parameter values.
    Y : array (n,)
        Response vector.
    X : array (n, p)
        Fixed effects design matrix.
    Z_info : dict
        Model-specific Z matrix info with key 'Z_blocks' for cluster models.
    model_type : str
        "corr", "indep", or "cross"
    n1, n2 : int
        Model dimensions.
    reml_fit : bool
        If True, fit the model with REML = True (for RSCR, LRT, WLD).

    Returns
    -------
    dict with keys 'PSCR', 'RSCR', 'LRT', 'WLD'
    """
    r = len(psi_true)

    # -----------------------------------------------------------------------
    # Compute Sigma and derivatives at TRUE psi
    # -----------------------------------------------------------------------
    sigma_info = compute_sigma_and_derivs(psi_true, X, Z_info, model_type, n1, n2)

    # -----------------------------------------------------------------------
    # PSCR: Profile score statistic at true psi
    # -----------------------------------------------------------------------
    S_ml, I_ml = compute_profile_score_and_info(Y, X, psi_true, sigma_info, model_type)
    try:
        I_inv = solve(I_ml, np.eye(r), assume_a='sym')
        pscr = float(S_ml.T @ I_inv @ S_ml)
    except np.linalg.LinAlgError:
        pscr = np.nan

    # -----------------------------------------------------------------------
    # RSCR: Restricted score statistic at true psi
    # -----------------------------------------------------------------------
    S_reml, I_reml = compute_reml_score_and_info(Y, X, psi_true, sigma_info, model_type)
    try:
        I_reml_inv = solve(I_reml, np.eye(r), assume_a='sym')
        rscr = float(S_reml.T @ I_reml_inv @ S_reml)
    except np.linalg.LinAlgError:
        rscr = np.nan

    # -----------------------------------------------------------------------
    # Wald and LRT: Need psi_hat from model fitting
    # -----------------------------------------------------------------------
    # Fit model using statsmodels MixedLM
    psi_hat = _fit_lmm_statsmodels(Y, X, Z_info, model_type, n1, n2,
                                    reml=reml_fit)

    if psi_hat is None:
        # Fitting failed — boundary or convergence issue
        return {"PSCR": pscr, "RSCR": rscr, "LRT": np.nan, "WLD": np.nan}

    # -----------------------------------------------------------------------
    # WLD: Wald statistic
    # TW = (ψ̂ - ψ)^T I_obs(ψ̂) (ψ̂ - ψ)
    # -----------------------------------------------------------------------
    sigma_info_hat = compute_sigma_and_derivs(psi_hat, X, Z_info, model_type, n1, n2)
    # Use expected information for Wald statistic (positive definite)
    _, I_exp_hat = compute_score_and_info(Y, X, psi_hat, sigma_info_hat,
                                           model_type, beta_known=None)

    est_err = psi_hat - psi_true
    try:
        wld = float(est_err.T @ I_exp_hat @ est_err)
        # Ensure non-negative (quadratic form with PD matrix)
        wld = max(wld, 0.0)
    except (np.linalg.LinAlgError, ValueError):
        wld = np.nan

    # -----------------------------------------------------------------------
    # LRT: Likelihood ratio statistic
    # TL = 2 * [ℓ(ψ̂) - ℓ(ψ)]
    # -----------------------------------------------------------------------
    ll_max = compute_loglik(Y, X, psi_hat, sigma_info_hat, model_type)
    ll_null = compute_loglik(Y, X, psi_true, sigma_info, model_type)
    lrt = 2.0 * (ll_max - ll_null)
    lrt = max(lrt, 0.0)  # Ensure non-negative

    return {"PSCR": pscr, "RSCR": rscr, "LRT": lrt, "WLD": wld}


def _compute_observed_info(Y, X, psi, sigma_info, model_type):
    """
    Compute observed Fisher information at psi_hat.

    The observed information differs from expected in that it uses
    the actual residuals rather than the expected value of the Hessian.

    For the normal LMM, the observed and expected information for ψ
    differ by terms involving third and fourth moments. Under normality,
    E[observed] = expected, but at the MLE they may differ.

    Observed: -∂²ℓ/∂ψⱼ∂ψₖ = 1/2 [tr(A_j A_k) - R^T (A_j A_k + A_k A_j) R + ...]
    """
    r = len(psi)
    beta_hat = compute_beta_hat(Y, X, psi, sigma_info, model_type)

    if sigma_info["model"] == "clusters":
        m, ni = sigma_info["m"], sigma_info["ni"]
        I_obs = np.zeros((r, r))
        for i in range(m):
            Xi = X[i*ni:(i+1)*ni, :]
            Yi = Y[i*ni:(i+1)*ni]
            ei = Yi - Xi @ beta_hat
            Si_half_inv = sigma_info["Sigma_i_half_inv"][i]
            Si_inv = sigma_info["Sigma_i_inv"][i]
            R_i = Si_half_inv @ ei

            A_list = []
            for j in range(r):
                dSigma_ij = sigma_info["dSigma_i_dpsi"][j][i]
                A_j = Si_half_inv @ dSigma_ij @ Si_half_inv
                A_list.append(A_j)

            for j in range(r):
                for k in range(j, r):
                    # Observed info: -∂²ℓ/∂ψⱼ∂ψₖ = 1/2 tr(A_j A_k) - R^T A_j A_k R
                    AjAk = A_list[j] @ A_list[k]
                    I_obs[j, k] += 0.5 * np.trace(AjAk) - R_i.T @ AjAk @ R_i

                    # Add the term from ∂²Σ/∂ψⱼ∂ψₖ (zero here since Σ is linear in ψ)
                    # And the cross term

        for j in range(r):
            for k in range(j):
                I_obs[j, k] = I_obs[k, j]

    else:
        Sigma_half_inv = sigma_info["Sigma_half_inv"]
        Sigma_inv = sigma_info["Sigma_inv"]
        resid = Y - X @ beta_hat
        R = Sigma_half_inv @ resid

        I_obs = np.zeros((r, r))
        A_list = []
        for j in range(r):
            A_j = Sigma_half_inv @ sigma_info["dSigma"][j] @ Sigma_half_inv
            A_list.append(A_j)

        for j in range(r):
            for k in range(j, r):
                AjAk = A_list[j] @ A_list[k]
                I_obs[j, k] = 0.5 * np.trace(AjAk) - R.T @ AjAk @ R

        for j in range(r):
            for k in range(j):
                I_obs[j, k] = I_obs[k, j]

    return None, I_obs  # Return score=None placeholder


def _fit_lmm_statsmodels(Y, X, Z_info, model_type, n1, n2, reml=True, maxiter=300):
    """
    Fit a linear mixed model using statsmodels MixedLM.

    Returns psi_hat (array) or None if fitting fails.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            if model_type in ("corr", "indep"):
                m = n1       # number of clusters
                ni = n2      # obs per cluster
                n = m * ni

                groups = np.repeat(np.arange(m), ni)

                # Build exog_re from Z blocks
                exog_re = np.zeros((n, 2))
                for i in range(m):
                    Zi = Z_info["Z_blocks"][i]
                    exog_re[i*ni:(i+1)*ni, :] = Zi

                model = sm.MixedLM(Y, X, groups, exog_re=exog_re)
                fit = model.fit(reml=reml, method='bfgs', maxiter=maxiter)

                cov_re = fit.cov_re
                sigma2 = fit.scale

                if model_type == "corr":
                    # cov_re is 2×2: [[var_int, cov], [cov, var_slope]]
                    psi_hat = np.array([
                        cov_re[0, 0], cov_re[0, 1],
                        cov_re[1, 1], sigma2
                    ])
                else:  # indep
                    psi_hat = np.array([
                        cov_re[0, 0], cov_re[1, 1], sigma2
                    ])

            elif model_type == "cross":
                # Use scipy optimization for crossed random effects
                # (statsmodels variance components interface is unstable)
                psi_hat = _fit_crossed_via_optimization(
                    Y, X, Z_info, n1, n2, reml=reml, maxiter=maxiter
                )

            return psi_hat

    except Exception:
        return None


def _fit_crossed_via_optimization(Y, X, Z_info, n1, n2, reml=True, maxiter=300):
    """
    Fit crossed random effects model using scipy optimization.

    Model: Y_ij = X_ij β + U1_i + U2_j + ε_ij
    Parameters: ψ = [ψ1, ψ2, ψ3] = [var(U1), var(U2), var(ε)]
    """
    from scipy.optimize import minimize

    n = n1 * n2
    r = 3

    # Precompute projection matrices for efficient Sigma computation
    # P1 = I_n1 ⊗ (1/n2)J_n2, P2 = (1/n1)J_n1 ⊗ I_n2
    ones_n1 = np.ones((n1, 1))
    ones_n2 = np.ones((n2, 1))
    P_bar_n1 = ones_n1 @ ones_n1.T / n1
    P_bar_n2 = ones_n2 @ ones_n2.T / n2
    P1 = np.kron(np.eye(n1), P_bar_n2)
    P2 = np.kron(P_bar_n1, np.eye(n2))

    # Precompute quantities for REML
    if reml:
        # Project out fixed effects using full QR
        Q_full, _ = np.linalg.qr(X, mode='complete')
        p = X.shape[1]
        V = Q_full[:, p:]  # n × (n-p) basis for orthogonal complement of X
        Y_tilde = V.T @ Y
        P1_tilde = V.T @ P1 @ V
        P2_tilde = V.T @ P2 @ V
        n_eff = n - p
    else:
        Y_tilde = Y
        P1_tilde = P1
        P2_tilde = P2
        n_eff = n

    def neg_reml_loglik(log_psi):
        """Negative REML log-likelihood (minimize this)."""
        psi1 = np.exp(log_psi[0])
        psi2 = np.exp(log_psi[1])
        psi3 = np.exp(log_psi[2])

        # Σ̃ = ψ1 n2 P̃1 + ψ2 n1 P̃2 + ψ3 I
        Sigma_tilde = psi1 * n2 * P1_tilde + psi2 * n1 * P2_tilde + psi3 * np.eye(n_eff)

        try:
            # Cholesky for stable computation
            L = np.linalg.cholesky(Sigma_tilde)
            logdet = 2.0 * np.sum(np.log(np.diag(L)))
            # Solve L x = Y_tilde
            alpha = np.linalg.solve(L, Y_tilde)
            quad = np.sum(alpha ** 2)
            return 0.5 * (logdet + quad)
        except np.linalg.LinAlgError:
            return 1e10

    # Initial values (use positive starting point)
    init = np.log([0.1, 0.1, 1.0])

    try:
        result = minimize(
            neg_reml_loglik, init,
            method='L-BFGS-B',
            options={'maxiter': maxiter, 'ftol': 1e-8}
        )

        if result.success or result.fun < 1e8:
            psi_hat = np.exp(result.x)
            psi_hat[psi_hat < 1e-8] = 0.0  # clamp near-zero
            return psi_hat
        else:
            return None
    except Exception:
        return None
