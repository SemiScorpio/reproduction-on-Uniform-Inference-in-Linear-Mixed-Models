"""
Core computations for linear mixed model inference.

Implements score, Fisher information, and log-likelihood for three model types:
- corr: independent clusters with correlated random intercept + slope
- indep: independent clusters with independent random intercept + slope
- cross: crossed random effects

Based on Ekvall & Bottai (2025), "Uniform inference in linear mixed models."
"""

import numpy as np
from scipy.linalg import sqrtm, solve, cholesky, det


# ---------------------------------------------------------------------------
# Helper: matrix square root and half-inverse
# ---------------------------------------------------------------------------

def mat_sqrt_inv(M):
    """Compute M^{-1/2} using eigendecomposition (symmetric M)."""
    eigvals, eigvecs = np.linalg.eigh(M)
    # M = V diag(λ) V^T, so M^{-1/2} = V diag(λ^{-1/2}) V^T
    return eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-15))) @ eigvecs.T


def mat_sqrt(M):
    """Compute M^{1/2} using eigendecomposition (symmetric M)."""
    eigvals, eigvecs = np.linalg.eigh(M)
    return eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 0))) @ eigvecs.T


# ---------------------------------------------------------------------------
# Model-specific: construct Sigma(psi) and dSigma/dpsi_j
# ---------------------------------------------------------------------------

def _psi_to_cov_matrix(psi, model_type):
    """
    Convert flat psi vector to structured covariance matrices.

    Parameters
    ----------
    psi : array, length r
        Variance-covariance parameters.
    model_type : str
        "corr", "indep", or "cross"

    Returns
    -------
    psi_cov : dict with model-specific covariance info
    """
    if model_type == "corr":
        # psi = [psi1, psi2, psi3, psi4], r=4
        # Psi1 = [[psi1, psi2], [psi2, psi3]]  (2x2 random effect covariance)
        # psi4 = error variance
        Psi1 = np.array([[psi[0], psi[1]],
                          [psi[1], psi[2]]])
        return {"psi_r": psi[3], "Psi1": Psi1, "q1": 2}

    elif model_type == "indep":
        # psi = [psi1, psi2, psi3], r=3
        # psi1 = var(random intercept), psi2 = var(random slope), psi3 = error var
        return {"psi_r": psi[2], "psi_re": np.array([psi[0], psi[1]])}

    elif model_type == "cross":
        # psi = [psi1, psi2, psi3], r=3
        # psi1 = var(first crossed RE), psi2 = var(second crossed RE), psi3 = error var
        return {"psi_r": psi[2], "psi_re": np.array([psi[0], psi[1]])}

    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def compute_sigma_and_derivs(psi, X, Z_info, model_type, n1, n2):
    """
    Compute Sigma = Z Psi Z^T + psi_r I and its derivatives.

    For independent cluster models, Sigma is block-diagonal.

    Parameters
    ----------
    psi : array (r,)
        Parameter vector.
    X : array (n, p)
        Design matrix for fixed effects.
    Z_info : dict
        Model-specific Z matrix information.
    model_type : str
    n1, n2 : int
        Dimensions (m clusters and obs per cluster for corr/indep;
                  n1, n2 for crossed).

    Returns
    -------
    Sigma_inv : array (n, n) or list of arrays
        Inverse of Sigma (full or block-diagonal).
    dSigma_dpsi : list of arrays
        dSigma/dpsi_j for each j.
    logdet_Sigma : float
        Log-determinant of Sigma.
    """
    n = X.shape[0]
    r = len(psi)

    if model_type in ("corr", "indep"):
        # Independent clusters, block-diagonal Sigma
        return _compute_sigma_clusters(psi, X, Z_info, model_type, n1, n2)
    elif model_type == "cross":
        return _compute_sigma_crossed(psi, X, Z_info, n1, n2)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def _compute_sigma_clusters(psi, X, Z_info, model_type, m, ni):
    """
    Block-diagonal Sigma for independent cluster models.

    Returns information needed for score/info computation without
    building the full n×n Sigma.
    """
    n = m * ni
    r = len(psi)

    # For each cluster, compute Sigma_i, its inverse, and derivatives
    Sigma_i_inv_list = []
    Sigma_i_half_inv_list = []
    dSigma_i_dpsi_list = [[] for _ in range(r)]
    logdet_Sigma = 0.0

    for i in range(m):
        # Extract cluster i's design matrices
        Xi = X[i*ni:(i+1)*ni, :]
        Zi = Z_info["Z_blocks"][i]

        if model_type == "corr":
            Psi1 = np.array([[psi[0], psi[1]], [psi[1], psi[2]]])
            psi_r = psi[3]
            q1 = 2

            Sigma_i = Zi @ Psi1 @ Zi.T + psi_r * np.eye(ni)

            # Derivatives: dSigma/dpsi_j
            # j=0 (psi1): ∂Σ/∂ψ1 = Z_i @ H1_i @ Z_i^T
            H1_i = np.array([[1, 0], [0, 0]])
            dSigma_i_0 = Zi @ H1_i @ Zi.T
            # j=1 (psi2): ∂Σ/∂ψ2 = Z_i @ H2_i @ Z_i^T
            H2_i = np.array([[0, 1], [1, 0]])
            dSigma_i_1 = Zi @ H2_i @ Zi.T
            # j=2 (psi3): ∂Σ/∂ψ3 = Z_i @ H3_i @ Z_i^T
            H3_i = np.array([[0, 0], [0, 1]])
            dSigma_i_2 = Zi @ H3_i @ Zi.T
            # j=3 (psi4): ∂Σ/∂ψ4 = I_{ni}
            dSigma_i_3 = np.eye(ni)

            dSigma_list = [dSigma_i_0, dSigma_i_1, dSigma_i_2, dSigma_i_3]

        elif model_type == "indep":
            psi_re = np.array([psi[0], psi[1]])  # variances of random effects
            psi_r = psi[2]

            # Zi = [Zi1, Zi2] where Zi1 is for random intercept, Zi2 for random slope
            Sigma_i = Zi @ np.diag(psi_re) @ Zi.T + psi_r * np.eye(ni)

            # Derivatives
            # j=0 (psi1): var of random intercept
            dSigma_i_0 = np.outer(Zi[:, 0], Zi[:, 0])  # Z_{i,1} Z_{i,1}^T
            # j=1 (psi2): var of random slope
            dSigma_i_1 = np.outer(Zi[:, 1], Zi[:, 1])  # Z_{i,2} Z_{i,2}^T
            # j=2 (psi3): error variance
            dSigma_i_2 = np.eye(ni)

            dSigma_list = [dSigma_i_0, dSigma_i_1, dSigma_i_2]

        # Compute Sigma_i^{-1} and Sigma_i^{-1/2}
        Sigma_i_inv = solve(Sigma_i, np.eye(ni), assume_a='sym')
        Sigma_i_half_inv = mat_sqrt_inv(Sigma_i)
        logdet_Sigma += np.linalg.slogdet(Sigma_i)[1]

        Sigma_i_inv_list.append(Sigma_i_inv)
        Sigma_i_half_inv_list.append(Sigma_i_half_inv)
        for j in range(r):
            dSigma_i_dpsi_list[j].append(dSigma_list[j])

    return {
        "model": "clusters",
        "Sigma_i_inv": Sigma_i_inv_list,
        "Sigma_i_half_inv": Sigma_i_half_inv_list,
        "dSigma_i_dpsi": dSigma_i_dpsi_list,
        "logdet_Sigma": logdet_Sigma,
        "m": m, "ni": ni, "r": r
    }


def _compute_sigma_crossed(psi, X, Z_info, n1, n2):
    """
    Crossed random effects model.

    Sigma = psi1 * n2 * P1 + psi2 * n1 * P2 + psi3 * I_n

    where P1 = I_{n1} ⊗ (1/n2) J_{n2}, P2 = (1/n1) J_{n1} ⊗ I_{n2}
    """
    n = n1 * n2
    r = len(psi)  # 3

    # Build the n1×n1 and n2×n2 projection matrices
    ones_n1 = np.ones((n1, 1))
    ones_n2 = np.ones((n2, 1))
    P_bar_n1 = ones_n1 @ ones_n1.T / n1  # n1 x n1 projection onto constant
    P_bar_n2 = ones_n2 @ ones_n2.T / n2  # n2 x n2 projection onto constant

    # Build P1 and P2
    P1 = np.kron(np.eye(n1), P_bar_n2)
    P2 = np.kron(P_bar_n1, np.eye(n2))

    # Sigma
    Sigma = psi[0] * n2 * P1 + psi[1] * n1 * P2 + psi[2] * np.eye(n)

    # Derivatives
    dSigma_0 = n2 * P1
    dSigma_1 = n1 * P2
    dSigma_2 = np.eye(n)

    # Direct computation (n is moderate: n1*n2 <= 1600)
    Sigma_inv = solve(Sigma, np.eye(n), assume_a='sym')
    Sigma_half_inv = mat_sqrt_inv(Sigma)
    logdet_Sigma = np.linalg.slogdet(Sigma)[1]

    return {
        "model": "full",
        "Sigma_inv": Sigma_inv,
        "Sigma_half_inv": Sigma_half_inv,
        "dSigma": [dSigma_0, dSigma_1, dSigma_2],
        "logdet_Sigma": logdet_Sigma,
        "r": r
    }


# ---------------------------------------------------------------------------
# Score, information, and log-likelihood
# ---------------------------------------------------------------------------

def compute_beta_hat(Y, X, psi, sigma_info, model_type):
    """
    Compute estimated fixed effects beta_hat(psi) = (X^T Σ^{-1} X)^{-1} X^T Σ^{-1} Y.
    """
    if sigma_info["model"] == "clusters":
        m, ni = sigma_info["m"], sigma_info["ni"]
        Xt_Sinv_X = np.zeros((X.shape[1], X.shape[1]))
        Xt_Sinv_Y = np.zeros(X.shape[1])
        for i in range(m):
            Xi = X[i*ni:(i+1)*ni, :]
            Yi = Y[i*ni:(i+1)*ni]
            Si_inv = sigma_info["Sigma_i_inv"][i]
            Xt_Sinv_X += Xi.T @ Si_inv @ Xi
            Xt_Sinv_Y += Xi.T @ Si_inv @ Yi
        beta_hat = solve(Xt_Sinv_X, Xt_Sinv_Y, assume_a='sym')
    else:
        Sigma_inv = sigma_info["Sigma_inv"]
        Xt_Sinv_X = X.T @ Sigma_inv @ X
        Xt_Sinv_Y = X.T @ Sigma_inv @ Y
        beta_hat = solve(Xt_Sinv_X, Xt_Sinv_Y, assume_a='sym')

    return beta_hat


def compute_score_and_info(Y, X, psi, sigma_info, model_type,
                           beta_known=None, reml=False):
    """
    Compute score vector S(psi) and Fisher information matrix I(psi).

    Score: S_j = 1/2 * [R^T A_j R - tr(A_j)]
    Info:  I_{ij} = 1/2 * tr(A_i A_j)

    where:
      R = Σ^{-1/2} (Y - Xβ)
      A_j = Σ^{-1/2} (∂Σ/∂ψ_j) Σ^{-1/2}

    Parameters
    ----------
    reml : bool
        If True, use the restricted likelihood (known beta=0 after transformation).
        This is handled externally by transforming Y and X before calling.
    beta_known : array or None
        If not None, use this beta (e.g., for score at true beta).
    """
    r = len(psi)
    n = X.shape[0]

    if beta_known is not None:
        beta = beta_known
    else:
        beta = compute_beta_hat(Y, X, psi, sigma_info, model_type)

    # Compute R = Σ^{-1/2} (Y - Xβ) and A_j matrices
    if sigma_info["model"] == "clusters":
        m, ni = sigma_info["m"], sigma_info["ni"]

        S = np.zeros(r)
        I_mat = np.zeros((r, r))

        for i in range(m):
            Xi = X[i*ni:(i+1)*ni, :]
            Yi = Y[i*ni:(i+1)*ni]
            resid_i = Yi - Xi @ beta

            Si_half_inv = sigma_info["Sigma_i_half_inv"][i]
            R_i = Si_half_inv @ resid_i  # white-noise-like residual

            # Compute A_j for each parameter
            A_list = []
            for j in range(r):
                dSigma_ij = sigma_info["dSigma_i_dpsi"][j][i]
                A_j = Si_half_inv @ dSigma_ij @ Si_half_inv
                A_list.append(A_j)

                # Score: S_j = 1/2 * (R^T A_j R - tr(A_j))
                S[j] += 0.5 * (R_i.T @ A_j @ R_i - np.trace(A_j))

            # Information: I_{jk} = 1/2 * tr(A_j A_k)
            for j in range(r):
                for k in range(j, r):
                    I_mat[j, k] += 0.5 * np.trace(A_list[j] @ A_list[k])

        # Fill lower triangle
        for j in range(r):
            for k in range(j):
                I_mat[j, k] = I_mat[k, j]

    else:
        # Full matrix (crossed random effects)
        Sigma_half_inv = sigma_info["Sigma_half_inv"]
        resid = Y - X @ beta
        R = Sigma_half_inv @ resid

        S = np.zeros(r)
        I_mat = np.zeros((r, r))
        A_list = []

        for j in range(r):
            A_j = Sigma_half_inv @ sigma_info["dSigma"][j] @ Sigma_half_inv
            A_list.append(A_j)
            S[j] = 0.5 * (R.T @ A_j @ R - np.trace(A_j))

        for j in range(r):
            for k in range(j, r):
                I_mat[j, k] = 0.5 * np.trace(A_list[j] @ A_list[k])

        for j in range(r):
            for k in range(j):
                I_mat[j, k] = I_mat[k, j]

    return S, I_mat


def compute_loglik(Y, X, psi, sigma_info, model_type, beta_known=None):
    """
    Compute log-likelihood (up to constant).

    ℓ = -1/2 * [log|Σ| + (Y-Xβ)^T Σ^{-1} (Y-Xβ)]

    For REML, the constant differs but differences are the same.
    """
    n = X.shape[0]

    if beta_known is not None:
        beta = beta_known
    else:
        beta = compute_beta_hat(Y, X, psi, sigma_info, model_type)

    logdet = sigma_info["logdet_Sigma"]

    # Compute quadratic form: (Y-Xβ)^T Σ^{-1} (Y-Xβ)
    if sigma_info["model"] == "clusters":
        m, ni = sigma_info["m"], sigma_info["ni"]
        quad = 0.0
        for i in range(m):
            Xi = X[i*ni:(i+1)*ni, :]
            Yi = Y[i*ni:(i+1)*ni]
            resid_i = Yi - Xi @ beta
            Si_inv = sigma_info["Sigma_i_inv"][i]
            quad += resid_i.T @ Si_inv @ resid_i
    else:
        resid = Y - X @ beta
        quad = resid.T @ sigma_info["Sigma_inv"] @ resid

    return -0.5 * (logdet + quad)


# ---------------------------------------------------------------------------
# Complete score and info computation for REML
# ---------------------------------------------------------------------------

def compute_reml_score_and_info(Y, X, psi, sigma_info, model_type):
    """
    Compute REML (restricted maximum likelihood) score and information.

    Uses the transformation approach: compute the likelihood of
    Ỹ = V^T Y where V^T X = 0, then apply ML formulas.

    This is more numerically stable than computing ML and adjusting,
    especially when p is large relative to n.
    """
    n, p = X.shape
    r = len(psi)

    # Compute V: basis for null space of X^T (i.e., V^T X = 0)
    # Use QR decomposition: X = Q R, then last n-p columns of Q span null space
    if p >= n:
        # Not enough df — return zeros
        return np.zeros(r), np.eye(r) * 1e-10

    Q_full, _ = np.linalg.qr(X, mode='complete')
    V = Q_full[:, p:]  # n × (n-p), V^T X = 0

    Y_tilde = V.T @ Y  # (n-p) × 1

    if sigma_info["model"] == "clusters":
        m, ni = sigma_info["m"], sigma_info["ni"]
        n_eff = n - p

        # Transform Sigma per cluster using V
        # Σ̃ = V^T Σ V = V^T (bdiag(Σ_i)) V
        # But we need to transform the residual and derivatives
        # For each cluster, we need:
        # Σ̃_i related quantities, R̃, and Ã_j

        # More efficient: compute Σ̃ = V^T Σ V directly
        # Σ = bdiag(Σ_1, ..., Σ_m)
        # V has rows organized by clusters
        # We compute Σ̃ by summing cluster contributions

        # Actually simpler: compute residuals e = Y - X beta_hat,
        # then R̃ = Σ^{-1/2} e (but project out X component)

        # Use the approach from the paper's supplement:
        # S̃_j = 1/2 [ẽ^T Σ^{-1} (∂Σ/∂ψ_j) Σ^{-1} ẽ - tr(P Σ^{-1} ∂Σ/∂ψ_j)]
        # where ẽ = Y - X β̂ and P = I - Σ^{-1} X (X^T Σ^{-1} X)^{-1} X^T

        beta_hat = compute_beta_hat(Y, X, psi, sigma_info, model_type)
        e = Y - X @ beta_hat  # n × 1

        # Compute X^T Σ^{-1} X and its inverse
        Xt_Sinv_X = np.zeros((p, p))
        Xt_Sinv_e = np.zeros(p)
        for i in range(m):
            Xi = X[i*ni:(i+1)*ni, :]
            Si_inv = sigma_info["Sigma_i_inv"][i]
            Xt_Sinv_X += Xi.T @ Si_inv @ Xi
            ei = e[i*ni:(i+1)*ni]
            Xt_Sinv_e += Xi.T @ Si_inv @ ei

        Xt_Sinv_X_inv = solve(Xt_Sinv_X, np.eye(p), assume_a='sym')

        S_reml = np.zeros(r)
        I_reml = np.zeros((r, r))

        for i in range(m):
            Xi = X[i*ni:(i+1)*ni, :]
            ei = e[i*ni:(i+1)*ni]
            Si_inv = sigma_info["Sigma_i_inv"][i]
            Si_half_inv = sigma_info["Sigma_i_half_inv"][i]

            # Compute Σ^{-1} e and Σ^{-1} X for this cluster
            Si_inv_ei = Si_inv @ ei
            Si_inv_Xi = Si_inv @ Xi

            A_list = []
            for j in range(r):
                dSigma_ij = sigma_info["dSigma_i_dpsi"][j][i]
                # Ã_j is the REML version: involves projection
                # Score: S̃_j = 1/2 [e^T Σ^{-1} dΣ_j Σ^{-1} e
                #                    - tr(Σ^{-1} dΣ_j)
                #                    + tr((X^T Σ^{-1} X)^{-1} X^T Σ^{-1} dΣ_j Σ^{-1} X)]

                # Score contribution (first two terms like ML)
                S_reml[j] += 0.5 * (Si_inv_ei.T @ dSigma_ij @ Si_inv_ei
                                     - np.trace(Si_inv @ dSigma_ij))

                # Information: need A_j for trace products
                A_j = Si_half_inv @ dSigma_ij @ Si_half_inv
                A_list.append(A_j)

            # Fill information matrix
            for j in range(r):
                for k in range(j, r):
                    I_reml[j, k] += 0.5 * np.trace(A_list[j] @ A_list[k])

        # REML score correction: add tr term involving X
        for i in range(m):
            Xi = X[i*ni:(i+1)*ni, :]
            Si_inv = sigma_info["Sigma_i_inv"][i]
            for j in range(r):
                dSigma_ij = sigma_info["dSigma_i_dpsi"][j][i]
                # Correction term for score
                S_reml[j] += 0.5 * np.trace(
                    Xt_Sinv_X_inv @ Xi.T @ Si_inv @ dSigma_ij @ Si_inv @ Xi
                )

        # REML information correction
        for i in range(m):
            Xi = X[i*ni:(i+1)*ni, :]
            Si_inv = sigma_info["Sigma_i_inv"][i]
            for j in range(r):
                for k in range(j, r):
                    dSigma_ij = sigma_info["dSigma_i_dpsi"][j][i]
                    dSigma_ik = sigma_info["dSigma_i_dpsi"][k][i]
                    # Correction: subtract term
                    Px_term = Si_inv @ Xi @ Xt_Sinv_X_inv @ Xi.T @ Si_inv
                    adj = 0.5 * np.trace(dSigma_ij @ Px_term @ dSigma_ik @ Si_inv)
                    I_reml[j, k] -= adj

        # Fill lower triangle
        for j in range(r):
            for k in range(j):
                I_reml[j, k] = I_reml[k, j]

    else:
        # Full matrix (crossed random effects)
        Sigma_half_inv = sigma_info["Sigma_half_inv"]
        Sigma_inv = sigma_info["Sigma_inv"]

        # REML transformation
        Sigma_tilde_inv = V.T @ Sigma_inv @ V  # not needed in this form
        # Instead, use the projection approach
        beta_hat = compute_beta_hat(Y, X, psi, sigma_info, model_type)
        e = Y - X @ beta_hat

        Xt_Sinv_X = X.T @ Sigma_inv @ X
        Xt_Sinv_X_inv = solve(Xt_Sinv_X, np.eye(p), assume_a='sym')

        S_reml = np.zeros(r)
        I_reml = np.zeros((r, r))
        A_list = []

        Sinv_e = Sigma_inv @ e
        for j in range(r):
            dSigma_j = sigma_info["dSigma"][j]
            A_j = Sigma_half_inv @ dSigma_j @ Sigma_half_inv
            A_list.append(A_j)

            # REML score
            S_reml[j] = 0.5 * (Sinv_e.T @ dSigma_j @ Sinv_e
                                - np.trace(Sigma_inv @ dSigma_j)
                                + np.trace(Xt_Sinv_X_inv @ X.T @ Sigma_inv @ dSigma_j @ Sigma_inv @ X))

        for j in range(r):
            for k in range(j, r):
                I_reml[j, k] = 0.5 * np.trace(A_list[j] @ A_list[k])

        # Correction
        Px = Sigma_inv @ X @ Xt_Sinv_X_inv @ X.T @ Sigma_inv
        for j in range(r):
            for k in range(j, r):
                dSigma_j = sigma_info["dSigma"][j]
                dSigma_k = sigma_info["dSigma"][k]
                adj = 0.5 * np.trace(dSigma_j @ Px @ dSigma_k @ Sigma_inv)
                I_reml[j, k] -= adj

        for j in range(r):
            for k in range(j):
                I_reml[j, k] = I_reml[k, j]

    return S_reml, I_reml


def compute_profile_score_and_info(Y, X, psi, sigma_info, model_type):
    """
    Compute profile score statistic.

    Profile score: replace β with β̂(ψ) in the score.
    The profile information is the same as the regular information (since
    the information matrix is block-diagonal in β and ψ).
    """
    # Under normality, the score for ψ using β̂(ψ) is the same as the REML score
    # when using the full likelihood. But the paper distinguishes PSCR from RSCR.
    #
    # PSCR: use ML with β profiled out
    # RSCR: use REML

    # Actually, looking at the paper more carefully:
    # PSCR = S(ψ; β̂)^T I(ψ)^{-1} S(ψ; β̂)
    # where S(ψ; β̂) is the score for ψ evaluated at β̂(ψ)
    # But wait, by definition, ∂ℓ/∂β|_{β̂} = 0, so the β-score is zero
    # The ψ-score at β̂(ψ) is what we compute.

    # The ML score for ψ at β̂(ψ) is exactly the same formula:
    # S_j(β̂, ψ) = 1/2 [R^T A_j R - tr(A_j)]
    # where R = Σ^{-1/2}(Y - Xβ̂(ψ))

    # This is what compute_score_and_info returns by default (beta_known=None)
    S, I_mat = compute_score_and_info(Y, X, psi, sigma_info, model_type,
                                       beta_known=None, reml=False)
    return S, I_mat
