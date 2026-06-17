"""
Simulation for Figure 3: Crossed random effects.

Replicates Figure 3 from Ekvall & Bottai (2025).

Compares PSCR, RSCR, LRT, WLD coverage at 95% confidence level.
Three settings: large n_min (40×40), small n_min (10×10), many predictors (20×20, p=80).
Varying psi1 = psi2 (variances of crossed random effects) near the boundary at 0.
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import time
from datetime import datetime

from utils import generate_data, get_paper_settings_cross, compute_coverage
from statistics import compute_all_statistics


def run_one_replication_cross(settings, rep_id, seed_base=1336):
    """Run a single replication for crossed random effects."""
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

        result = {
            "rep": rep_id,
            "n1": settings["n1"],
            "n2": settings["n2"],
            "p": settings["p"],
            "psi1": float(psi[0]),
            "psi2": float(psi[1]),
            "psi3": float(psi[2]),
            "model_type": settings["model_type"],
            "label": settings["label"],
            "PSCR": stats["PSCR"],
            "RSCR": stats["RSCR"],
            "LRT": stats["LRT"],
            "WLD": stats["WLD"],
        }
        return result

    except Exception as e:
        return {
            "rep": rep_id,
            "n1": settings["n1"],
            "n2": settings["n2"],
            "p": settings["p"],
            "psi1": float(settings["psi"][0]),
            "psi2": float(settings["psi"][1]),
            "psi3": float(settings["psi"][2]),
            "model_type": settings["model_type"],
            "label": settings["label"],
            "PSCR": np.nan, "RSCR": np.nan, "LRT": np.nan, "WLD": np.nan,
        }


def run_sim_cross(n_reps=2000, n_jobs=-1, verbose=True):
    """
    Run the crossed random effects simulation.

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
    settings_list = get_paper_settings_cross()
    total = len(settings_list) * n_reps

    if verbose:
        print(f"Simulation: crossed random effects")
        print(f"  Settings: {len(settings_list)}")
        print(f"  Reps per setting: {n_reps}")
        print(f"  Total replications: {total}")
        print(f"  Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        t0 = time.time()

    all_results = []
    for setting in settings_list:
        results = Parallel(n_jobs=n_jobs, verbose=0)(
            delayed(run_one_replication_cross)(setting, k)
            for k in range(n_reps)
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
    print("=" * 60)
    print("TESTING: crossed random effects simulation")
    print("=" * 60)
    raw, cov = run_sim_cross(n_reps=50, n_jobs=4, verbose=True)

    print("\nCoverage summary (crossed random effects):")
    large_cov = cov[cov["n1"] == 40]
    for _, row in large_cov.iterrows():
        if row["stat"] in ["RSCR", "LRT", "WLD"]:
            print(f"  psi1=psi2={row['psi1']:.4f} {row['stat']}: "
                  f"coverage={row['coverage']:.4f} (SE={row['se']:.4f})")

    raw.to_csv("results_cross_raw.csv", index=False)
    cov.to_csv("results_cross_coverage.csv", index=False)
    print("\nResults saved.")
