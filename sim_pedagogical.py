"""
Pedagogical experiments: simplified settings to illustrate key ideas.

Experiment 1: Single variance component, boundary proximity
- Model: Y_ij = β_0 + U_i + ε_ij, U_i ~ N(0, ψ₁), ε_ij ~ N(0, 1)
- Vary ψ₁ from 0 (boundary) to large values
- Show how Wald/LRT/Score coverage depends on ψ₁ and sample size

Experiment 2: Distribution of test statistics as function of ψ₁
- Q-Q plots for different ψ₁ values showing convergence to χ²
- Visualization of the bound a(v, ψ) from Lemma 5

Experiment 3: Expected vs observed information
- Compare coverage using I_expected vs I_observed for all statistics
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.linalg import solve
import time
from datetime import datetime

from utils import generate_data, compute_coverage
from core import (compute_sigma_and_derivs, compute_score_and_info,
                  compute_reml_score_and_info, compute_loglik,
                  compute_beta_hat, mat_sqrt_inv)
from statistics import compute_all_statistics


# =========================================================================
# Experiment 1: Coverage vs psi1 for different sample sizes
# =========================================================================

def get_settings_pedagogical():
    """Generate settings for pedagogical Experiment 1."""
    settings_list = []

    # Model: random intercept only, 3 obs per cluster
    # Y_ij = β_0 + β_1 X_ij + U_i + ε_ij
    # U_i ~ N(0, ψ), ε_ij ~ N(0, 1)

    for m in [10, 30, 50, 100, 200]:
        for psi1 in np.concatenate([
            [0.0, 1e-6, 1e-4, 1e-3, 5e-3],
            np.linspace(0.01, 0.5, 15),
            np.linspace(0.6, 2.0, 8),
        ]):
            settings_list.append({
                "n1": m, "n2": 3, "p": 2,
                "psi": [psi1, 0.0, 1.0],  # ψ₁=variance, ψ₂=0 (no slope RE), ψ₃=1 (error)
                "model_type": "indep",
                "label": f"ped_m{m}_psi{psi1:.6f}"
            })

    return settings_list


def run_pedagogical_coverage(n_reps=2000, n_jobs=-1):
    """
    Run Experiment 1: coverage vs psi1 for different sample sizes.
    """
    settings_list = get_settings_pedagogical()
    total = len(settings_list) * n_reps

    print(f"Pedagogical Experiment 1: Coverage vs psi₁")
    print(f"  Settings: {len(settings_list)}, Reps/setting: {n_reps}")
    print(f"  Total: {total}")
    t0 = time.time()

    all_results = []
    for setting in settings_list:
        results = Parallel(n_jobs=n_jobs, verbose=0)(
            delayed(_run_one_ped)(setting, k) for k in range(n_reps)
        )
        all_results.extend(results)

    raw_df = pd.DataFrame(all_results)
    coverage = compute_coverage(raw_df)

    elapsed = time.time() - t0
    n_valid = raw_df["RSCR"].notna().sum()
    print(f"  Time: {elapsed:.1f}s, Valid: {n_valid}/{total}")

    return raw_df, coverage


def _run_one_ped(settings, rep_id, seed_base=1336):
    """Single replication for pedagogical experiment."""
    seed = seed_base + rep_id * 10000 + hash(settings["label"]) % 10000
    np.random.seed(seed)

    try:
        Y, X, Z_info, psi, _ = generate_data(settings, seed=seed)
        stats = compute_all_statistics(
            psi, Y, X, Z_info,
            settings["model_type"],
            settings["n1"], settings["n2"],
            reml_fit=True
        )
        return {
            "rep": rep_id, "n1": settings["n1"], "n2": settings["n2"],
            "p": settings["p"], "psi1": float(psi[0]), "psi2": float(psi[1]),
            "psi3": float(psi[2]),
            "model_type": settings["model_type"], "label": settings["label"],
            "PSCR": stats["PSCR"], "RSCR": stats["RSCR"],
            "LRT": stats["LRT"], "WLD": stats["WLD"],
        }
    except Exception:
        return {
            "rep": rep_id, "n1": settings["n1"], "n2": settings["n2"],
            "p": settings["p"], "psi1": float(settings["psi"][0]),
            "psi2": float(settings["psi"][1]), "psi3": float(settings["psi"][2]),
            "model_type": settings["model_type"], "label": settings["label"],
            "PSCR": np.nan, "RSCR": np.nan, "LRT": np.nan, "WLD": np.nan,
        }


# =========================================================================
# Experiment 2: Empirical distribution of test statistics
# =========================================================================

def run_empirical_distribution(m=50, ni=3, psi1=0.01, n_reps=5000, seed=1336):
    """
    Generate empirical quantiles of the three test statistics at a given psi1.

    This allows making Q-Q plots to see how close each statistic is to χ².
    """
    np.random.seed(seed)

    settings = {
        "n1": m, "n2": ni, "p": 2,
        "psi": [psi1, 0.0, 1.0],
        "model_type": "indep",
        "label": f"emp_dist_m{m}_psi{psi1}"
    }

    Y, X, Z_info, psi_true, _ = generate_data(settings, seed=seed)

    # Compute test statistics under MANY replications
    stats_all = {"PSCR": [], "RSCR": [], "LRT": [], "WLD": []}

    for k in range(n_reps):
        np.random.seed(seed + k + 1)

        try:
            # Regenerate Y for same X, Z (or regenerate everything)
            Y_k, _, _, _, _ = generate_data(settings, seed=seed + k + 1)
            stats = compute_all_statistics(
                psi_true, Y_k, X, Z_info,
                settings["model_type"],
                settings["n1"], settings["n2"],
                reml_fit=True
            )
            for key in stats_all:
                stats_all[key].append(stats[key])
        except Exception:
            for key in stats_all:
                stats_all[key].append(np.nan)

    # Convert to arrays
    for key in stats_all:
        stats_all[key] = np.array(stats_all[key])

    r = len(psi_true)  # 3
    chi2_quantiles = np.random.chisquare(r, n_reps * 10)

    # Empirical vs theoretical quantiles
    probs = np.linspace(0.01, 0.99, 99)
    results = {"prob": probs}
    results["chi2_q"] = np.quantile(chi2_quantiles, probs)

    for stat_name in ["PSCR", "RSCR", "LRT", "WLD"]:
        vals = stats_all[stat_name]
        vals = vals[~np.isnan(vals)]
        if len(vals) > 0:
            results[f"{stat_name}_q"] = np.quantile(vals, probs)
        else:
            results[f"{stat_name}_q"] = np.full_like(probs, np.nan)

    return results


# =========================================================================
# Experiment 3: Expected vs Observed Information
# =========================================================================

def compute_stat_with_info_type(psi_true, Y, X, Z_info, model_type, n1, n2,
                                 use_expected=True):
    """
    Compute all four test statistics using either expected or observed information.

    For score statistics (PSCR, RSCR): replace I(ψ)^{-1} with I_obs(ψ)^{-1}
    For Wald: compare I_exp(ψ̂) vs I_obs(ψ̂)
    """
    r = len(psi_true)
    sigma_info = compute_sigma_and_derivs(psi_true, X, Z_info, model_type, n1, n2)

    stats = {}

    # --- Score statistics ---
    S_ml, I_ml = compute_score_and_info(Y, X, psi_true, sigma_info, model_type)
    S_reml, I_reml = compute_reml_score_and_info(Y, X, psi_true, sigma_info, model_type)

    if use_expected:
        I_ml_use, I_reml_use = I_ml, I_reml
    else:
        # Compute observed info at true psi
        _, I_obs = _compute_observed_info_at_true(Y, X, psi_true, sigma_info, model_type)
        # Same for REML (observed REML info)
        I_ml_use = I_obs
        I_reml_use = I_obs  # Approximate: same form

    try:
        I_inv = solve(I_ml_use, np.eye(r), assume_a='sym')
        stats["PSCR"] = float(S_ml.T @ I_inv @ S_ml)
    except np.linalg.LinAlgError:
        stats["PSCR"] = np.nan

    try:
        I_reml_inv = solve(I_reml_use, np.eye(r), assume_a='sym')
        stats["RSCR"] = float(S_reml.T @ I_reml_inv @ S_reml)
    except np.linalg.LinAlgError:
        stats["RSCR"] = np.nan

    # --- Wald and LRT: need psi_hat ---
    from statistics import _fit_lmm_statsmodels
    psi_hat = _fit_lmm_statsmodels(Y, X, Z_info, model_type, n1, n2, reml=True)

    if psi_hat is not None:
        sigma_info_hat = compute_sigma_and_derivs(psi_hat, X, Z_info, model_type, n1, n2)
        _, I_hat = compute_score_and_info(Y, X, psi_hat, sigma_info_hat, model_type)

        est_err = psi_hat - psi_true
        try:
            stats["WLD"] = float(est_err.T @ I_hat @ est_err)
        except (np.linalg.LinAlgError, ValueError):
            stats["WLD"] = np.nan

        ll_max = compute_loglik(Y, X, psi_hat, sigma_info_hat, model_type)
        ll_null = compute_loglik(Y, X, psi_true, sigma_info, model_type)
        stats["LRT"] = max(2.0 * (ll_max - ll_null), 0.0)
    else:
        stats["WLD"] = np.nan
        stats["LRT"] = np.nan

    return stats


def _compute_observed_info_at_true(Y, X, psi, sigma_info, model_type):
    """Compute observed information at true psi."""
    # Same as _compute_observed_info in statistics.py but for known psi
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
            R_i = Si_half_inv @ ei

            A_list = []
            for j in range(r):
                dSigma_ij = sigma_info["dSigma_i_dpsi"][j][i]
                A_j = Si_half_inv @ dSigma_ij @ Si_half_inv
                A_list.append(A_j)

            for j in range(r):
                for k in range(j, r):
                    AjAk = A_list[j] @ A_list[k]
                    I_obs[j, k] += 0.5 * np.trace(AjAk) - R_i.T @ AjAk @ R_i
        for j in range(r):
            for k in range(j):
                I_obs[j, k] = I_obs[k, j]
    else:
        Sigma_half_inv = sigma_info["Sigma_half_inv"]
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

    return None, I_obs


def run_expected_vs_observed(n_reps=1000, n_jobs=-1):
    """Compare expected vs observed information for score statistics."""
    import warnings
    warnings.filterwarnings("ignore")

    # Use a few representative settings
    settings_list = []
    for m in [30, 100]:
        for psi1 in [0.001, 0.01, 0.1, 0.5, 1.0]:
            settings_list.append({
                "n1": m, "n2": 3, "p": 2,
                "psi": [psi1, 0.0, 1.0],
                "model_type": "indep",
                "label": f"ev_m{m}_psi{psi1:.4f}"
            })

    print(f"Experiment 3: Expected vs Observed Information")
    print(f"  Settings: {len(settings_list)}, Reps/setting: {n_reps}")

    all_results = []
    for setting in settings_list:
        for k in range(n_reps):
            seed = 1336 + k * 10000 + hash(setting["label"]) % 10000
            np.random.seed(seed)

            try:
                Y, X, Z_info, psi, _ = generate_data(setting, seed=seed)

                stats_exp = compute_stat_with_info_type(
                    psi, Y, X, Z_info, setting["model_type"],
                    setting["n1"], setting["n2"], use_expected=True
                )
                stats_obs = compute_stat_with_info_type(
                    psi, Y, X, Z_info, setting["model_type"],
                    setting["n1"], setting["n2"], use_expected=False
                )

                for info_type, stats in [("expected", stats_exp), ("observed", stats_obs)]:
                    all_results.append({
                        "rep": k, "n1": setting["n1"], "n2": setting["n2"],
                        "p": setting["p"], "psi1": float(psi[0]),
                        "psi2": float(psi[1]), "psi3": float(psi[2]),
                        "model_type": setting["model_type"],
                        "label": setting["label"], "info_type": info_type,
                        "PSCR": stats["PSCR"], "RSCR": stats["RSCR"],
                        "LRT": stats["LRT"], "WLD": stats["WLD"],
                    })
            except Exception:
                pass

    raw_df = pd.DataFrame(all_results)
    return raw_df


# =========================================================================
# Main test
# =========================================================================

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")

    print("=" * 60)
    print("PEDAGOGICAL EXPERIMENTS")
    print("=" * 60)

    # Quick test
    print("\n--- Experiment 1: Coverage vs psi1 (small test) ---")
    raw1, cov1 = run_pedagogical_coverage(n_reps=100, n_jobs=4)

    print("\nCoverage preview:")
    for m in [30, 100]:
        subset = cov1[(cov1["n1"] == m) & (cov1["stat"].isin(["RSCR", "LRT", "WLD"]))]
        for _, row in subset.iterrows():
            if row["psi1"] < 0.05:  # Near boundary
                print(f"  m={m:.0f} psi1={row['psi1']:.4f} {row['stat']}: "
                      f"{row['coverage']:.4f}")

    raw1.to_csv("results_pedagogical_raw.csv", index=False)
    cov1.to_csv("results_pedagogical_coverage.csv", index=False)

    print("\n--- Experiment 2: Empirical distribution ---")
    emp = run_empirical_distribution(m=50, ni=3, psi1=0.01, n_reps=1000)
    for stat in ["PSCR", "RSCR", "LRT", "WLD"]:
        vals = emp[f"{stat}_q"]
        chi = emp["chi2_q"]
        # Mean deviation from chi-squared line
        dev = np.nanmean(np.abs(vals - chi))
        print(f"  {stat}: mean |Q-Q deviation| = {dev:.3f}")

    print("\n--- Experiment 3: Expected vs Observed ---")
    raw3 = run_expected_vs_observed(n_reps=100, n_jobs=4)
    print(f"  Results: {len(raw3)} rows")

    print("\nAll tests completed.")
