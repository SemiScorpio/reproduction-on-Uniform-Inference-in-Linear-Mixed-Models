"""
Simulation for Figure 2: Independent clusters with correlated random effects.

Replicates Figure 2 from Ekvall & Bottai (2025).

Compares PSCR, RSCR, LRT, WLD coverage at 95% confidence level.
Three settings: large sample (m=500), small sample (m=20), many predictors (m=200, p=100).
Varying psi2 (correlation between random effects) near the boundary at -1.
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import time
from datetime import datetime

from utils import generate_data, get_paper_settings_corr, compute_coverage
from statistics import compute_all_statistics


def run_one_replication(settings, rep_id, seed_base=1336):
    """
    Run a single replication: generate data and compute all four test statistics.

    Returns dict with test statistic values and settings.
    """
    seed = seed_base + rep_id * 10000 + hash(settings["label"]) % 10000
    np.random.seed(seed)

    try:
        # Generate data
        Y, X, Z_info, psi, _ = generate_data(settings, seed=seed)

        # Compute test statistics
        stats = compute_all_statistics(
            psi, Y, X, Z_info,
            settings["model_type"],
            settings["n1"], settings["n2"],
            reml_fit=True
        )

        result = {
            "rep": rep_id,
            "n1": settings["n1"],
            "n2": settings["n2"],
            "p": settings["p"],
            "psi1": float(psi[0]),
            "psi2": float(psi[1]) if len(psi) > 1 else np.nan,
            "psi3": float(psi[2]) if len(psi) > 2 else np.nan,
            "psi4": float(psi[3]) if len(psi) > 3 else np.nan,
            "model_type": settings["model_type"],
            "label": settings["label"],
            "PSCR": stats["PSCR"],
            "RSCR": stats["RSCR"],
            "LRT": stats["LRT"],
            "WLD": stats["WLD"],
        }
        return result

    except Exception as e:
        # Return NaN for failed replications
        return {
            "rep": rep_id,
            "n1": settings["n1"],
            "n2": settings["n2"],
            "p": settings["p"],
            "psi1": float(settings["psi"][0]) if isinstance(settings["psi"], (list, np.ndarray)) else np.nan,
            "psi2": float(settings["psi"][1]) if len(settings["psi"]) > 1 else np.nan,
            "psi3": float(settings["psi"][2]) if len(settings["psi"]) > 2 else np.nan,
            "psi4": float(settings["psi"][3]) if len(settings["psi"]) > 3 else np.nan,
            "model_type": settings["model_type"],
            "label": settings["label"],
            "PSCR": np.nan, "RSCR": np.nan, "LRT": np.nan, "WLD": np.nan,
        }


def run_sim_corr(n_reps=2000, n_jobs=-1, verbose=True):
    """
    Run the correlated random effects simulation.

    Parameters
    ----------
    n_reps : int — number of replications per setting (paper uses 10000)
    n_jobs : int — number of parallel jobs (-1 = all cores)
    verbose : bool

    Returns
    -------
    raw_results : DataFrame
    coverage : DataFrame
    """
    settings_list = get_paper_settings_corr()
    total = len(settings_list) * n_reps

    if verbose:
        print(f"Simulation: correlated random effects")
        print(f"  Settings: {len(settings_list)}")
        print(f"  Reps per setting: {n_reps}")
        print(f"  Total replications: {total}")
        print(f"  Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        t0 = time.time()

    # Run all replications in parallel
    all_results = []
    for setting in settings_list:
        results = Parallel(n_jobs=n_jobs, verbose=0)(
            delayed(run_one_replication)(setting, k) for k in range(n_reps)
        )
        all_results.extend(results)

    raw_df = pd.DataFrame(all_results)

    if verbose:
        elapsed = time.time() - t0
        n_valid = raw_df["RSCR"].notna().sum()
        print(f"  Completed: {elapsed:.1f}s")
        print(f"  Valid replications: {n_valid}/{total}")
        print(f"  End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Compute coverage
    coverage = compute_coverage(raw_df)

    return raw_df, coverage


if __name__ == "__main__":
    # Quick test with few reps
    print("=" * 60)
    print("TESTING: correlated random effects simulation")
    print("=" * 60)
    raw, cov = run_sim_corr(n_reps=50, n_jobs=4, verbose=True)

    print("\nCoverage summary (correlated random effects):")
    # Show large sample results
    large_cov = cov[cov["n1"] == 500]
    for _, row in large_cov.iterrows():
        if row["stat"] in ["RSCR", "LRT", "WLD"]:
            print(f"  psi2={row['psi2']:.3f} {row['stat']}: "
                  f"coverage={row['coverage']:.4f} (SE={row['se']:.4f})")

    # Save
    raw.to_csv("results_corr_raw.csv", index=False)
    cov.to_csv("results_corr_coverage.csv", index=False)
    print("\nResults saved.")
