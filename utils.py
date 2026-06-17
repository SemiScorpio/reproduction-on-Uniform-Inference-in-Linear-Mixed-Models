"""
Data generation and simulation utilities for LMM numerical experiments.

Generates data for three model types:
- corr: independent clusters with correlated random intercept + slope
- indep: independent clusters with independent random intercept + slope
- cross: crossed random effects
"""

import numpy as np
from scipy.linalg import cholesky

# Suppress numerical warnings from near-singular matrices at boundary
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', 'divide by zero')
warnings.filterwarnings('ignore', 'invalid value')


def _generate_errors(n, scale, dist="normal"):
    """Generate n i.i.d. errors with given scale (sqrt of variance)."""
    if dist == "normal":
        return np.random.randn(n) * scale
    elif dist == "t5":
        return np.random.standard_t(5, n) * scale / np.sqrt(5/3)
    elif dist == "t3":
        return np.random.standard_t(3, n) * scale / np.sqrt(3)
    else:
        return np.random.randn(n) * scale


# ---------------------------------------------------------------------------
# Random seed management
# ---------------------------------------------------------------------------

def set_seed(seed=1336):
    """Set random seed for reproducibility."""
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def generate_data(settings, seed=None):
    """
    Generate one dataset given simulation settings.

    Parameters
    ----------
    settings : dict with keys:
        n1, n2 : int — dimensions (m clusters × ni per cluster, or n1 × n2 crossed)
        p : int — number of fixed effects (including intercept)
        psi : array — true parameter values
        model_type : str — "corr", "indep", or "cross"

    Returns
    -------
    Y, X, Z_info (dict), psi (array), model_params (dict)
    """
    if seed is not None:
        np.random.seed(seed)

    n1 = settings["n1"]
    n2 = settings["n2"]
    p = settings["p"]
    psi = np.asarray(settings["psi"])
    model_type = settings["model_type"]

    error_dist = settings.get("error_dist", "normal")  # "normal", "t5", "t3"

    if model_type in ("corr", "indep"):
        return _generate_cluster_data(n1, n2, p, psi, model_type, error_dist)
    elif model_type == "cross":
        return _generate_cross_data(n1, n2, p, psi, error_dist)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def _generate_cluster_data(m, ni, p, psi, model_type, error_dist="normal"):
    """
    Generate data for independent cluster models.

    Parameters
    ----------
    m : int — number of clusters
    ni : int — observations per cluster
    p : int — number of fixed effects
    psi : array — true parameters
    model_type : str — "corr" or "indep"

    Returns
    -------
    Y : array (n,)
    X : array (n, p)
    Z_info : dict with key 'Z_blocks' (list of m arrays, each ni × q1)
    psi : array
    """
    n = m * ni

    # Generate X: first column = 1 (intercept), rest ~ Uniform(-1, 1)
    X = np.zeros((n, p))
    X[:, 0] = 1.0
    if p > 1:
        X[:, 1:] = np.random.uniform(-1, 1, size=(n, p - 1))

    # Generate fixed effects beta ~ N(0, 1) (drawn once per simulation setting)
    beta = np.random.randn(p)

    # Generate Z matrices per cluster
    Z_blocks = []
    for i in range(m):
        Xi = X[i*ni:(i+1)*ni, :]
        Zi = Xi[:, :2]  # First two columns of X: intercept + slope
        Z_blocks.append(Zi)

    # Generate random effects and errors
    if model_type == "corr":
        # psi = [psi1, psi2, psi3, psi4]
        q1 = 2  # random intercept + random slope
        Psi1 = np.array([[psi[0], psi[1]], [psi[1], psi[2]]])
        psi_r = psi[3]

        # Use eigendecomposition (more robust than Cholesky near boundary)
        eigvals, eigvecs = np.linalg.eigh(Psi1)
        eigvals = np.maximum(eigvals, 0.0)  # ensure non-negative
        L = eigvecs @ np.diag(np.sqrt(eigvals))

        # Generate errors
        E = _generate_errors(n, np.sqrt(max(psi_r, 1e-15)), error_dist)

        # Build Y cluster by cluster (avoids large kronecker products)
        Y = X @ beta
        for i in range(m):
            U_i = L @ np.random.randn(q1)
            Y[i*ni:(i+1)*ni] += Z_blocks[i] @ U_i
        Y += E

    elif model_type == "indep":
        # psi = [psi1, psi2, psi3]
        psi_r = psi[2]

        # Independent random effects
        U1 = np.random.randn(m) * np.sqrt(max(psi[0], 0))
        U2 = np.random.randn(m) * np.sqrt(max(psi[1], 0))

        E = _generate_errors(n, np.sqrt(max(psi_r, 1e-15)), error_dist)

        Y = X @ beta
        for i in range(m):
            Y[i*ni:(i+1)*ni] += Z_blocks[i][:, 0] * U1[i]
            Y[i*ni:(i+1)*ni] += Z_blocks[i][:, 1] * U2[i]
        Y += E

    Z_info = {"Z_blocks": Z_blocks, "model_type": model_type}
    model_params = {"beta": beta}

    return Y, X, Z_info, psi, model_params


def _generate_cross_data(n1, n2, p, psi, error_dist="normal"):
    """
    Generate data for crossed random effects model.

    Y_{ij} = X_{ij}^T β + U_{1i} + U_{2j} + ε_{ij}

    Parameters
    ----------
    n1, n2 : int — dimensions of crossed factors
    p : int — number of fixed effects
    psi : array [psi1, psi2, psi3] — variances of RE1, RE2, and error

    Returns
    -------
    Y : array (n1*n2,)
    X : array (n1*n2, p)
    Z_info : dict
    psi : array
    """
    n = n1 * n2

    # Generate X
    X = np.zeros((n, p))
    X[:, 0] = 1.0
    if p > 1:
        X[:, 1:] = np.random.uniform(-1, 1, size=(n, p - 1))

    beta = np.random.randn(p)

    # Generate crossed random effects
    U1 = np.random.randn(n1) * np.sqrt(max(psi[0], 0))
    U2 = np.random.randn(n2) * np.sqrt(max(psi[1], 0))

    # Expand to all observations
    # Y_{ij} = X_{ij} β + U_{1i} + U_{2j} + ε_{ij}
    U1_expanded = np.repeat(U1, n2)
    U2_expanded = np.tile(U2, n1)

    E = _generate_errors(n, np.sqrt(max(psi[2], 1e-15)), error_dist)

    Y = X @ beta + U1_expanded + U2_expanded + E

    # Z_info stores the original Z matrices (n × n1 and n × n2)
    Z_info = {
        "model_type": "cross",
        "n1": n1,
        "n2": n2
    }

    model_params = {"beta": beta, "U1": U1, "U2": U2}

    return Y, X, Z_info, psi, model_params


# ---------------------------------------------------------------------------
# Simulation settings presets (matching the paper)
# ---------------------------------------------------------------------------

def get_paper_settings_corr():
    """
    Settings for Figure 2: independent clusters with correlated random effects.

    Returns list of settings dicts.
    """
    settings_list = []

    # (a) Large sample: m=500, ni=3, p=2
    for psi2 in np.linspace(-1.0, -0.8, 10):
        settings_list.append({
            "n1": 500, "n2": 3, "p": 2,
            "psi": [1.0, psi2, 1.0, 1.0],
            "model_type": "corr",
            "label": f"large_corr_{psi2:.3f}"
        })

    # (b) Small sample: m=20, ni=3, p=2
    for psi2 in np.linspace(-1.0, -0.2, 10):
        settings_list.append({
            "n1": 20, "n2": 3, "p": 2,
            "psi": [1.0, psi2, 1.0, 1.0],
            "model_type": "corr",
            "label": f"small_corr_{psi2:.3f}"
        })

    # (c) Many predictors: m=200, ni=3, p=100
    for psi2 in np.linspace(-1.0, -0.4, 10):
        settings_list.append({
            "n1": 200, "n2": 3, "p": 100,
            "psi": [1.0, psi2, 1.0, 1.0],
            "model_type": "corr",
            "label": f"manypred_corr_{psi2:.3f}"
        })

    return settings_list


def get_paper_settings_cross():
    """
    Settings for Figure 3: crossed random effects.

    Returns list of settings dicts.
    """
    settings_list = []

    # (a) Large n_min: n1=40, n2=40, p=2
    for psi_val in np.linspace(0.0, 0.04, 10):
        settings_list.append({
            "n1": 40, "n2": 40, "p": 2,
            "psi": [psi_val, psi_val, 1.0],
            "model_type": "cross",
            "label": f"large_cross_{psi_val:.4f}"
        })

    # (b) Small n_min: n1=10, n2=10, p=2
    for psi_val in np.linspace(0.0, 0.5, 10):
        settings_list.append({
            "n1": 10, "n2": 10, "p": 2,
            "psi": [psi_val, psi_val, 1.0],
            "model_type": "cross",
            "label": f"small_cross_{psi_val:.4f}"
        })

    # (c) Many predictors: n1=20, n2=20, p=80
    for psi_val in np.linspace(0.0, 0.15, 10):
        settings_list.append({
            "n1": 20, "n2": 20, "p": 80,
            "psi": [psi_val, psi_val, 1.0],
            "model_type": "cross",
            "label": f"manypred_cross_{psi_val:.4f}"
        })

    return settings_list


def compute_coverage(df, alpha=0.05):
    """
    Compute coverage probabilities from simulation results.

    Parameters
    ----------
    df : DataFrame with columns PSCR, RSCR, LRT, WLD and grouping columns.
    alpha : significance level.

    Returns
    -------
    DataFrame with coverage and SE for each statistic.
    """
    import pandas as pd

    df_copy = df.copy()

    # Determine degrees of freedom per model type
    df_copy["df"] = df_copy["model_type"].map({"corr": 4, "indep": 3, "cross": 3})
    crit = {d: np.percentile(np.random.chisquare(d, 100000), 95)
             for d in [3, 4]}

    # Use all grouping columns that exist
    group_cols = ["model_type", "n1", "n2", "p", "psi1", "psi2", "psi3", "psi4"]
    group_cols = [c for c in group_cols if c in df_copy.columns]

    grouped = df_copy.groupby(group_cols, dropna=False)

    results = []
    for name, group in grouped:
        # name is a tuple of values matching group_cols
        d = group["df"].iloc[0]
        crit_val = crit[d]

        for stat in ["PSCR", "RSCR", "LRT", "WLD"]:
            vals = group[stat].dropna()
            if len(vals) > 0:
                prop = (vals < crit_val).mean()
                se = np.sqrt(prop * (1 - prop) / len(vals))
            else:
                prop, se = np.nan, np.nan

            row = {col: val for col, val in zip(group_cols, name)}
            row["stat"] = stat
            row["coverage"] = prop
            row["se"] = se
            row["n_reps"] = len(vals)
            results.append(row)

    return pd.DataFrame(results)


def get_pedagogical_settings():
    """
    Settings for simplified pedagogical experiments.

    Model: Y_i ~ N(β_0, σ²_b + σ²_e) with n independent obs,
           or Y_ij = β_0 + U_i + ε_ij with m clusters of size ni.

    We vary psi1 (=σ²_b) from 0 to some upper bound, for different sample sizes.
    """
    settings_list = []

    # Single variance component, simple structure
    # Model: Y_ij = β_0 + U_i + ε_ij, U_i ~ N(0, ψ₁), ε_ij ~ N(0, 1)
    # This matches the "indep" type with ψ₂ = 0 (no random slope)

    for m in [20, 50, 100, 500]:
        for psi1 in np.concatenate([
            np.linspace(0.0, 0.01, 10),     # very close to boundary
            np.linspace(0.05, 0.5, 10),     # near boundary
            np.linspace(1.0, 5.0, 5)        # far from boundary
        ]):
            settings_list.append({
                "n1": m, "n2": 3, "p": 2,
                "psi": [psi1, 0.0, 1.0],    # ψ₁=varying, ψ₂=0, ψ₃=1
                "model_type": "indep",
                "label": f"pedag_m{m}_psi{psi1:.4f}"
            })

    return settings_list
