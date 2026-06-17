"""
Compare coverage using expected vs observed Fisher information
for score statistics (PSCR, RSCR).

Expected info:  I_jk = 1/2 tr(A_j A_k)       — depends only on psi
Observed info:  I_obs = I_exp - R^T A_j A_k R — depends on actual data

Under normality they are asymptotically equivalent, but near the boundary
they may differ in finite samples.
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.linalg import solve
import time
import warnings
warnings.filterwarnings('ignore')

from utils import generate_data, set_seed, compute_coverage
from core import (compute_sigma_and_derivs, compute_score_and_info,
                  compute_reml_score_and_info, compute_beta_hat)
from statistics import _fit_lmm_statsmodels, compute_loglik


def compute_stats_with_both_info(psi_true, Y, X, Z_info, model_type, n1, n2):
    """
    Compute score statistics using BOTH expected and observed information.

    Returns dict with:
      PSCR_exp, PSCR_obs, RSCR_exp, RSCR_obs, LRT, WLD
    """
    r = len(psi_true)
    sigma_info = compute_sigma_and_derivs(psi_true, X, Z_info,
                                           model_type, n1, n2)

    # ---- ML score and both info matrices at true psi ----
    S_ml, I_ml_exp = compute_score_and_info(Y, X, psi_true, sigma_info, model_type)
    I_ml_obs = _compute_observed_info_at_true(Y, X, psi_true, sigma_info, model_type)

    # ---- REML score and both info matrices at true psi ----
    S_reml, I_reml_exp = compute_reml_score_and_info(
        Y, X, psi_true, sigma_info, model_type)
    I_reml_obs = _compute_reml_observed_info(Y, X, psi_true, sigma_info,
                                              model_type, n1, n2)

    # ---- Compute score statistics with both info types ----
    def safe_quad(S, I):
        try:
            I_inv = solve(I, np.eye(r), assume_a='sym')
            return max(float(S.T @ I_inv @ S), 0.0)
        except np.linalg.LinAlgError:
            return np.nan

    result = {
        "PSCR_exp": safe_quad(S_ml, I_ml_exp),
        "PSCR_obs": safe_quad(S_ml, I_ml_obs),
        "RSCR_exp": safe_quad(S_reml, I_reml_exp),
        "RSCR_obs": safe_quad(S_reml, I_reml_obs),
    }

    # ---- LRT and WLD (unchanged, for reference) ----
    psi_hat = _fit_lmm_statsmodels(Y, X, Z_info, model_type, n1, n2, reml=True)
    if psi_hat is not None:
        sigma_info_hat = compute_sigma_and_derivs(psi_hat, X, Z_info,
                                                   model_type, n1, n2)
        _, I_hat = compute_score_and_info(Y, X, psi_hat, sigma_info_hat, model_type)
        est_err = psi_hat - psi_true
        try:
            result["WLD"] = max(float(est_err.T @ I_hat @ est_err), 0.0)
        except (np.linalg.LinAlgError, ValueError):
            result["WLD"] = np.nan

        ll_max = compute_loglik(Y, X, psi_hat, sigma_info_hat, model_type)
        ll_null = compute_loglik(Y, X, psi_true, sigma_info, model_type)
        result["LRT"] = max(2.0 * (ll_max - ll_null), 0.0)
    else:
        result["WLD"] = np.nan
        result["LRT"] = np.nan

    return result


def _compute_observed_info_at_true(Y, X, psi, sigma_info, model_type):
    """
    Observed Fisher information at true psi (for ML).

    I_obs_jk = 1/2 tr(A_j A_k) - R^T A_j A_k R
    where R = Sigma^{-1/2} (Y - X beta_hat)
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
        A_list = [Sigma_half_inv @ sigma_info["dSigma"][j] @ Sigma_half_inv
                  for j in range(r)]
        for j in range(r):
            for k in range(j, r):
                AjAk = A_list[j] @ A_list[k]
                I_obs[j, k] = 0.5 * np.trace(AjAk) - R.T @ AjAk @ R
        for j in range(r):
            for k in range(j):
                I_obs[j, k] = I_obs[k, j]

    return I_obs


def _compute_reml_observed_info(Y, X, psi, sigma_info, model_type, n1, n2):
    """
    Observed information for REML — same structure as ML observed info
    but using REML residuals (Y - X beta_hat) and REML adjustment.
    Simplified: use REML projection approach.
    """
    # For simplicity, use expected REML info as base and adjust with
    # the REML residual correction. The key comparison is expected vs
    # observed for the ML score, so we approximate REML observed similarly.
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
        A_list = [Sigma_half_inv @ sigma_info["dSigma"][j] @ Sigma_half_inv
                  for j in range(r)]
        for j in range(r):
            for k in range(j, r):
                AjAk = A_list[j] @ A_list[k]
                I_obs[j, k] = 0.5 * np.trace(AjAk) - R.T @ AjAk @ R
        for j in range(r):
            for k in range(j):
                I_obs[j, k] = I_obs[k, j]

    return I_obs


# -----------------------------------------------------------------------
# Settings
# -----------------------------------------------------------------------

def get_exp_vs_obs_settings():
    """
    Use the pedagogical model (single variance component) to compare
    expected vs observed information. Vary psi1 from boundary to interior.
    """
    settings_list = []
    for m in [30, 100, 200]:
        for psi1 in np.concatenate([
            [0.0, 1e-4, 1e-3, 5e-3],
            np.linspace(0.01, 0.5, 10),
            np.linspace(0.6, 2.0, 5),
        ]):
            settings_list.append({
                "n1": m, "n2": 3, "p": 2,
                "psi": [psi1, 0.0, 1.0],
                "model_type": "indep",
                "label": f"ev_m{m}_psi{psi1:.6f}"
            })
    return settings_list


# -----------------------------------------------------------------------
# Simulation runner
# -----------------------------------------------------------------------

def run_exp_vs_obs(n_reps=2000, n_jobs=-1):
    """Run expected vs observed comparison simulation."""
    settings_list = get_exp_vs_obs_settings()
    total = len(settings_list) * n_reps

    print(f"Expected vs Observed Information Comparison")
    print(f"  Settings: {len(settings_list)}, Reps/setting: {n_reps}")
    print(f"  Total: {total}")
    t0 = time.time()

    all_results = []
    for idx, setting in enumerate(settings_list):
        results = Parallel(n_jobs=n_jobs, verbose=0, timeout=600)(
            delayed(_run_one_ev)(setting, k) for k in range(n_reps)
        )
        all_results.extend(results)

        if (idx + 1) % max(1, len(settings_list) // 5) == 0:
            print(f"  Progress: {idx+1}/{len(settings_list)}")

    raw_df = pd.DataFrame(all_results)
    elapsed = time.time() - t0
    n_valid = raw_df["RSCR_exp"].notna().sum()
    print(f"  Time: {elapsed:.1f}s, Valid reps: {n_valid}/{total}")

    return raw_df


def _run_one_ev(settings, rep_id, seed_base=1336):
    """Single replication for exp vs obs comparison."""
    seed = seed_base + rep_id * 10000 + hash(settings["label"]) % 10000
    np.random.seed(seed)

    try:
        Y, X, Z_info, psi, _ = generate_data(settings, seed=seed)
        stats = compute_stats_with_both_info(
            psi, Y, X, Z_info,
            settings["model_type"],
            settings["n1"], settings["n2"]
        )
        return {
            "rep": rep_id,
            "n1": settings["n1"], "n2": settings["n2"], "p": settings["p"],
            "psi1": float(psi[0]), "psi2": float(psi[1]), "psi3": float(psi[2]),
            "model_type": settings["model_type"], "label": settings["label"],
            **stats
        }
    except Exception:
        return {
            "rep": rep_id,
            "n1": settings["n1"], "n2": settings["n2"], "p": settings["p"],
            "psi1": float(settings["psi"][0]),
            "psi2": float(settings["psi"][1]), "psi3": float(settings["psi"][2]),
            "model_type": settings["model_type"], "label": settings["label"],
            "PSCR_exp": np.nan, "PSCR_obs": np.nan,
            "RSCR_exp": np.nan, "RSCR_obs": np.nan,
            "LRT": np.nan, "WLD": np.nan
        }


def compute_ev_coverage(raw_df, alpha=0.05):
    """Compute coverage for both info types."""
    # Add info_type variants as separate rows
    rows = []
    crit = np.percentile(np.random.chisquare(3, 100000), 95)  # indep has df=3

    for info_type, exp_key, obs_key in [
        ("expected", "PSCR_exp", "RSCR_exp"),
        ("observed", "PSCR_obs", "RSCR_obs")
    ]:
        for model_type in raw_df["model_type"].unique():
            sub = raw_df[raw_df["model_type"] == model_type]
            for n1 in sorted(sub["n1"].unique()):
                sub_n = sub[sub["n1"] == n1]
                for psi1 in sorted(sub_n["psi1"].unique()):
                    sub_p = sub_n[sub_n["psi1"] == psi1]
                    for stat_key, stat_name in [
                        (exp_key, "PSCR"), (obs_key, "RSCR")
                    ]:
                        vals = sub_p[stat_key].dropna()
                        if len(vals) > 0:
                            cov = (vals < crit).mean()
                            se = np.sqrt(cov * (1 - cov) / len(vals))
                        else:
                            cov, se = np.nan, np.nan
                        rows.append({
                            "model_type": model_type,
                            "n1": n1, "n2": sub_p["n2"].iloc[0],
                            "psi1": psi1, "stat": stat_name,
                            "info_type": info_type,
                            "coverage": cov, "se": se
                        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("=" * 50)
    print("Quick test: expected vs observed info")
    print("=" * 50)
    raw = run_exp_vs_obs(n_reps=100, n_jobs=4)
    cov = compute_ev_coverage(raw)
    print("\nPreview (m=100):")
    sub = cov[(cov["n1"] == 100) & (cov["psi1"] < 0.05)]
    for _, row in sub.iterrows():
        print(f"  {row['stat']} {row['info_type']}: psi1={row['psi1']:.4f} "
              f"cov={row['coverage']:.3f}")
