"""
Robustness to non-normal errors: compare coverage under t-distributed errors.

Uses the pedagogical model (single variance component).
Compares 3 error distributions: normal, t_5, t_3.
Score statistics still use expected information I_jk = 1/2 tr(A_j A_k),
which is derived under normality. Under t-errors, this info matrix is
misspecified — we study how much coverage degrades.
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import time
import warnings
warnings.filterwarnings('ignore')

from utils import generate_data, set_seed
from core import (compute_sigma_and_derivs, compute_score_and_info,
                  compute_reml_score_and_info, compute_loglik, compute_beta_hat)
from statistics import _fit_lmm_statsmodels
from scipy.linalg import solve


def compute_stats_robust(psi_true, Y, X, Z_info, model_type, n1, n2):
    """Same as compute_all_statistics but self-contained to avoid statsmodels import issues."""
    r = len(psi_true)
    sigma_info = compute_sigma_and_derivs(psi_true, X, Z_info, model_type, n1, n2)

    S_ml, I_ml = compute_score_and_info(Y, X, psi_true, sigma_info, model_type)
    S_reml, I_reml = compute_reml_score_and_info(Y, X, psi_true, sigma_info, model_type)

    def safe_quad(S, I):
        try:
            I_inv = solve(I, np.eye(r), assume_a='sym')
            return max(float(S.T @ I_inv @ S), 0.0)
        except np.linalg.LinAlgError:
            return np.nan

    result = {
        "PSCR": safe_quad(S_ml, I_ml),
        "RSCR": safe_quad(S_reml, I_reml),
    }

    psi_hat = _fit_lmm_statsmodels(Y, X, Z_info, model_type, n1, n2, reml=True)
    if psi_hat is not None:
        sigma_info_hat = compute_sigma_and_derivs(psi_hat, X, Z_info, model_type, n1, n2)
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


def get_robustness_settings():
    """Settings: vary error distribution (normal / t5 / t3) over psi1 grid."""
    settings_list = []
    for error_dist in ["normal", "t5", "t3"]:
        for m in [30, 100, 200]:
            for psi1 in np.concatenate([
                [0.0, 1e-3, 5e-3],
                np.linspace(0.01, 0.5, 8),
                np.linspace(0.6, 2.0, 4),
            ]):
                settings_list.append({
                    "n1": m, "n2": 3, "p": 2,
                    "psi": [psi1, 0.0, 1.0],
                    "model_type": "indep",
                    "error_dist": error_dist,
                    "label": f"rob_{error_dist}_m{m}_psi{psi1:.6f}"
                })
    return settings_list


def run_robustness(n_reps=2000, n_jobs=-1):
    settings_list = get_robustness_settings()
    total = len(settings_list) * n_reps

    print(f"Robustness to non-normal errors")
    print(f"  Dists: normal, t5, t3 × m=30/100/200 × {15} psi1 values")
    print(f"  Settings: {len(settings_list)}, Reps/setting: {n_reps}")
    t0 = time.time()

    all_results = []
    for idx, setting in enumerate(settings_list):
        results = Parallel(n_jobs=n_jobs, verbose=0, timeout=600)(
            delayed(_run_one_rob)(setting, k) for k in range(n_reps)
        )
        all_results.extend(results)
        if (idx + 1) % max(1, len(settings_list) // 5) == 0:
            print(f"  Progress: {idx+1}/{len(settings_list)}")

    raw_df = pd.DataFrame(all_results)
    elapsed = time.time() - t0
    print(f"  Time: {elapsed:.1f}s, Valid: {raw_df['RSCR'].notna().sum()}/{total}")
    return raw_df


def _run_one_rob(settings, rep_id, seed_base=1336):
    seed = seed_base + rep_id * 10000 + hash(settings["label"]) % 10000
    np.random.seed(seed)
    try:
        Y, X, Z_info, psi, _ = generate_data(settings, seed=seed)
        stats = compute_stats_robust(psi, Y, X, Z_info,
                                      settings["model_type"],
                                      settings["n1"], settings["n2"])
        return {
            "rep": rep_id, "n1": settings["n1"], "n2": settings["n2"],
            "p": settings["p"], "psi1": float(psi[0]),
            "error_dist": settings["error_dist"], "label": settings["label"],
            **stats
        }
    except Exception:
        return {
            "rep": rep_id, "n1": settings["n1"], "n2": settings["n2"],
            "p": settings["p"], "psi1": float(settings["psi"][0]),
            "error_dist": settings["error_dist"], "label": settings["label"],
            "PSCR": np.nan, "RSCR": np.nan, "LRT": np.nan, "WLD": np.nan,
        }


def compute_robustness_coverage(raw_df, alpha=0.05):
    """Compute coverage grouped by error_dist, m, psi1, stat."""
    crit = np.percentile(np.random.chisquare(3, 100000), 95)
    rows = []
    for error_dist in raw_df["error_dist"].unique():
        sub_d = raw_df[raw_df["error_dist"] == error_dist]
        for n1 in sorted(sub_d["n1"].unique()):
            sub_m = sub_d[sub_d["n1"] == n1]
            for psi1 in sorted(sub_m["psi1"].unique()):
                sub_p = sub_m[sub_m["psi1"] == psi1]
                for stat in ["RSCR", "LRT", "WLD"]:
                    vals = sub_p[stat].dropna()
                    if len(vals) > 0:
                        cov = (vals < crit).mean()
                        se = np.sqrt(cov * (1 - cov) / len(vals))
                    else:
                        cov, se = np.nan, np.nan
                    rows.append({
                        "error_dist": error_dist, "n1": n1, "psi1": psi1,
                        "stat": stat, "coverage": cov, "se": se
                    })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("=" * 50)
    print("Quick test: robustness (50 reps)")
    print("=" * 50)
    raw = run_robustness(n_reps=50, n_jobs=4)
    cov = compute_robustness_coverage(raw)
    print("\nPreview (m=100, RSCR):")
    sub = cov[(cov["n1"]==100) & (cov["stat"]=="RSCR") & (cov["psi1"]<0.05)]
    for _, row in sub.iterrows():
        print(f"  {row['error_dist']}: psi1={row['psi1']:.4f} cov={row['coverage']:.3f}")
