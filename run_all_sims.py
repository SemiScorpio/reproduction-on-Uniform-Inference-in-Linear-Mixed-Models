#!/usr/bin/env python3
"""
Master script to run all simulations and generate figures.

Usage:
    python run_all_sims.py [--reps N] [--jobs J] [--quick]

Options:
    --reps N    Number of replications per setting (default: 2000)
    --jobs J    Number of parallel jobs (default: all cores)
    --quick     Run with very few reps (50) to test pipeline
    --skip-cross  Skip crossed random effects (slower due to optimization)

Examples:
    python run_all_sims.py --quick              # Quick pipeline test
    python run_all_sims.py --reps 1000 --jobs 8  # Medium run
    python run_all_sims.py --reps 5000 --jobs 16 # Full run
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import generate_data, set_seed, compute_coverage
from statistics import compute_all_statistics
from plot_all import (plot_corr_results, plot_cross_results,
                       plot_pedagogical_results, plot_qq_results,
                       plot_expected_vs_observed)

set_seed(1336)


def main():
    parser = argparse.ArgumentParser(description='Run LMM uniform inference simulations')
    parser.add_argument('--reps', type=int, default=2000, help='Reps per setting')
    parser.add_argument('--jobs', type=int, default=-1, help='Parallel jobs')
    parser.add_argument('--quick', action='store_true', help='Quick test with 50 reps')
    parser.add_argument('--skip-cross', action='store_true', help='Skip crossed RE')
    parser.add_argument('--output', type=str, default='./results/', help='Output directory')
    args = parser.parse_args()

    if args.quick:
        args.reps = 50

    os.makedirs(args.output, exist_ok=True)
    os.makedirs('./figures/', exist_ok=True)

    print('=' * 70)
    print('UNIFORM INFERENCE IN LINEAR MIXED MODELS — SIMULATIONS')
    print(f'  Replications per setting: {args.reps}')
    print(f'  Parallel jobs: {args.jobs}')
    print(f'  Output: {args.output}')
    print('=' * 70)

    t_start = time.time()

    # =====================================================================
    # 1. Correlated random effects (Figure 2)
    # =====================================================================
    print('\n' + '=' * 70)
    print('SIMULATION 1: Correlated random effects (Figure 2)')
    print('=' * 70)

    corr_settings = _get_corr_settings()
    corr_raw = _run_simulation(corr_settings, args.reps, args.jobs, "corr")
    corr_raw.to_csv(os.path.join(args.output, 'corr_raw.csv'), index=False)

    corr_cov = compute_coverage(corr_raw)
    corr_cov.to_csv(os.path.join(args.output, 'corr_coverage.csv'), index=False)
    print(f'\n  Corr coverage summary:')
    _print_coverage_summary(corr_cov)

    # =====================================================================
    # 2. Crossed random effects (Figure 3) — optional due to speed
    # =====================================================================
    if not args.skip_cross:
        print('\n' + '=' * 70)
        print('SIMULATION 2: Crossed random effects (Figure 3)')
        print('=' * 70)

        cross_settings = _get_cross_settings()
        cross_raw = _run_simulation(cross_settings, args.reps, args.jobs, "cross")
        cross_raw.to_csv(os.path.join(args.output, 'cross_raw.csv'), index=False)

        cross_cov = compute_coverage(cross_raw)
        cross_cov.to_csv(os.path.join(args.output, 'cross_coverage.csv'), index=False)
        print(f'\n  Cross coverage summary:')
        _print_coverage_summary(cross_cov)
    else:
        cross_cov = None

    # =====================================================================
    # 3. Pedagogical experiments (new exploration)
    # =====================================================================
    print('\n' + '=' * 70)
    print('SIMULATION 3: Pedagogical experiments')
    print('=' * 70)

    ped_settings = _get_pedagogical_settings()
    ped_raw = _run_simulation(ped_settings, args.reps, args.jobs, "pedagogical")
    ped_raw.to_csv(os.path.join(args.output, 'pedagogical_raw.csv'), index=False)

    ped_cov = compute_coverage(ped_raw)
    ped_cov.to_csv(os.path.join(args.output, 'pedagogical_coverage.csv'), index=False)
    print(f'\n  Pedagogical coverage summary:')
    _print_coverage_summary(ped_cov)

    # =====================================================================
    # 4. Generate figures
    # =====================================================================
    print('\n' + '=' * 70)
    print('GENERATING FIGURES')
    print('=' * 70)

    plot_corr_results(corr_cov, save_path='./figures/fig_corr.pdf')
    plot_corr_results(corr_cov, save_path='./figures/fig_corr.png')

    if cross_cov is not None:
        plot_cross_results(cross_cov, save_path='./figures/fig_cross.pdf')
        plot_cross_results(cross_cov, save_path='./figures/fig_cross.png')

    plot_pedagogical_results(ped_cov,
                              save_path='./figures/fig_pedagogical.pdf')
    plot_pedagogical_results(ped_cov,
                              save_path='./figures/fig_pedagogical.png')

    elapsed = time.time() - t_start
    print(f'\nTotal time: {elapsed:.1f}s ({elapsed/60:.1f} min)')
    print('Done! Results in:', args.output)
    print('Figures in: ./figures/')


# =========================================================================
# Simulation settings (matching the paper)
# =========================================================================

def _get_corr_settings():
    """Settings for Figure 2."""
    s = []
    # (a) Large sample: m=500, p=2
    for psi2 in np.linspace(-1.0, -0.8, 10):
        s.append({'n1': 500, 'n2': 3, 'p': 2,
                   'psi': [1.0, psi2, 1.0, 1.0], 'model_type': 'corr',
                   'label': f'corr_large_{psi2:.3f}'})
    # (b) Small sample: m=20, p=2
    for psi2 in np.linspace(-1.0, -0.2, 10):
        s.append({'n1': 20, 'n2': 3, 'p': 2,
                   'psi': [1.0, psi2, 1.0, 1.0], 'model_type': 'corr',
                   'label': f'corr_small_{psi2:.3f}'})
    # (c) Many predictors: m=200, p=100
    for psi2 in np.linspace(-1.0, -0.4, 10):
        s.append({'n1': 200, 'n2': 3, 'p': 100,
                   'psi': [1.0, psi2, 1.0, 1.0], 'model_type': 'corr',
                   'label': f'corr_manypred_{psi2:.3f}'})
    return s


def _get_cross_settings():
    """Settings for Figure 3."""
    s = []
    # (a) Large n_min: n1=40, n2=40, p=2
    for psi_v in np.linspace(0.0, 0.04, 10):
        s.append({'n1': 40, 'n2': 40, 'p': 2,
                   'psi': [psi_v, psi_v, 1.0], 'model_type': 'cross',
                   'label': f'cross_large_{psi_v:.4f}'})
    # (b) Small n_min: n1=10, n2=10, p=2
    for psi_v in np.linspace(0.0, 0.5, 10):
        s.append({'n1': 10, 'n2': 10, 'p': 2,
                   'psi': [psi_v, psi_v, 1.0], 'model_type': 'cross',
                   'label': f'cross_small_{psi_v:.4f}'})
    # (c) Many predictors: n1=20, n2=20, p=80
    for psi_v in np.linspace(0.0, 0.15, 10):
        s.append({'n1': 20, 'n2': 20, 'p': 80,
                   'psi': [psi_v, psi_v, 1.0], 'model_type': 'cross',
                   'label': f'cross_manypred_{psi_v:.4f}'})
    return s


def _get_pedagogical_settings():
    """Simplified settings for pedagogical exploration."""
    s = []
    for m in [10, 30, 50, 100, 200]:
        for psi1 in np.concatenate([
            [0.0, 1e-4, 1e-3, 5e-3],
            np.linspace(0.01, 0.5, 12),
            np.linspace(0.6, 2.0, 6),
        ]):
            s.append({'n1': m, 'n2': 3, 'p': 2,
                       'psi': [psi1, 0.0, 1.0], 'model_type': 'indep',
                       'label': f'ped_m{m}_psi{psi1:.6f}'})
    return s


# =========================================================================
# Simulation engine
# =========================================================================

def _run_simulation(settings_list, n_reps, n_jobs, label):
    """Run simulation for all settings."""
    from joblib import Parallel, delayed

    total = len(settings_list) * n_reps
    print(f'  Settings: {len(settings_list)}, Reps/setting: {n_reps}, '
          f'Total: {total}')
    t0 = time.time()

    all_results = []
    for idx, setting in enumerate(settings_list):
        if n_jobs == 1:
            results = [_run_one_rep(setting, k) for k in range(n_reps)]
        else:
            results = Parallel(n_jobs=n_jobs, verbose=0, timeout=600)(
                delayed(_run_one_rep)(setting, k) for k in range(n_reps)
            )
        all_results.extend(results)

        if (idx + 1) % max(1, len(settings_list) // 5) == 0:
            print(f'    Progress: {idx+1}/{len(settings_list)} settings '
                  f'({(idx+1)/len(settings_list)*100:.0f}%)')

    raw_df = pd.DataFrame(all_results)
    elapsed = time.time() - t0
    n_valid = raw_df["RSCR"].notna().sum()
    print(f'  Time: {elapsed:.1f}s, Valid reps: {n_valid}/{total}')

    return raw_df


def _run_one_rep(settings, rep_id, seed_base=1336):
    """Single replication."""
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
            "rep": rep_id,
            "n1": settings["n1"], "n2": settings["n2"], "p": settings["p"],
            "psi1": float(psi[0]),
            "psi2": float(psi[1]) if len(psi) > 1 else np.nan,
            "psi3": float(psi[2]) if len(psi) > 2 else np.nan,
            "psi4": float(psi[3]) if len(psi) > 3 else np.nan,
            "model_type": settings["model_type"],
            "label": settings["label"],
            "PSCR": stats["PSCR"], "RSCR": stats["RSCR"],
            "LRT": stats["LRT"], "WLD": stats["WLD"],
        }
    except Exception:
        return {
            "rep": rep_id,
            "n1": settings["n1"], "n2": settings["n2"], "p": settings["p"],
            "psi1": float(settings["psi"][0]),
            "psi2": float(settings["psi"][1]) if len(settings["psi"]) > 1 else np.nan,
            "psi3": float(settings["psi"][2]) if len(settings["psi"]) > 2 else np.nan,
            "psi4": float(settings["psi"][3]) if len(settings["psi"]) > 3 else np.nan,
            "model_type": settings["model_type"],
            "label": settings["label"],
            "PSCR": np.nan, "RSCR": np.nan, "LRT": np.nan, "WLD": np.nan,
        }


def _print_coverage_summary(cov_df):
    """Print a compact coverage summary."""
    if cov_df is None or len(cov_df) == 0:
        print('    No data')
        return

    # Group by model_type if available
    if 'model_type' in cov_df.columns:
        for mt in cov_df['model_type'].unique():
            sub = cov_df[cov_df['model_type'] == mt]
            _print_summary_for_group(sub, f'  [{mt}]')
    else:
        _print_summary_for_group(cov_df, '')


def _print_summary_for_group(sub, prefix):
    """Print coverage summary for one model group."""
    # Find grouping columns
    for col in ['n1', 'n2', 'p']:
        if col in sub.columns:
            for val in sorted(sub[col].unique()):
                subset = sub[sub[col] == val]
                for stat in ['RSCR', 'LRT', 'WLD']:
                    stat_rows = subset[subset['stat'] == stat]
                    if len(stat_rows) > 0:
                        mean_cov = stat_rows['coverage'].mean()
                        min_cov = stat_rows['coverage'].min()
                        max_cov = stat_rows['coverage'].max()
                        print(f'    {prefix} {col}={val} {stat}: '
                              f'mean={mean_cov:.3f} [{min_cov:.3f}, {max_cov:.3f}]')


if __name__ == '__main__':
    main()
