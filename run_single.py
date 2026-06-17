#!/usr/bin/env python3
"""
Run a single simulation experiment.

Usage:
    python run_single.py corr     [--reps 2000] [--jobs 8]
    python run_single.py cross    [--reps 2000] [--jobs 8] [--score-only]
    python run_single.py ped      [--reps 2000] [--jobs 8]
    python run_single.py ev       [--reps 2000] [--jobs 8]
    python run_single.py all      [--reps 2000] [--jobs 8] [--skip-cross]

    python run_single.py plot     # regenerate figures from saved data
"""
import sys
sys.path.insert(0, '.')
import argparse
import os
import time
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')


def main():
    parser = argparse.ArgumentParser(description='Run one simulation experiment')
    parser.add_argument('experiment', nargs='?', default='corr',
                        choices=['corr', 'cross', 'ped', 'ev', 'rob', 'bound', 'all', 'plot'],
                        help='Which experiment to run')
    parser.add_argument('--reps', type=int, default=2000,
                        help='Replications per setting')
    parser.add_argument('--jobs', type=int, default=-1,
                        help='Parallel workers (default: all cores)')
    parser.add_argument('--score-only', action='store_true',
                        help='cross: only compute PSCR/RSCR, skip LRT/WLD (much faster)')
    parser.add_argument('--skip-cross', action='store_true',
                        help='all: skip crossed random effects')
    args = parser.parse_args()

    os.makedirs('results', exist_ok=True)
    os.makedirs('figures', exist_ok=True)

    if args.experiment == 'plot':
        _plot_all()
        return

    experiments = (['corr', 'cross', 'ped', 'ev', 'rob', 'bound'] if args.experiment == 'all'
                   else [args.experiment])

    if args.skip_cross and 'cross' in experiments:
        experiments.remove('cross')

    for exp in experiments:
        t0 = time.time()
        print(f'\n{"="*60}')
        print(f'Running: {exp} ({args.reps} reps)')
        print(f'{"="*60}')

        if exp == 'corr':
            run_corr(args.reps, args.jobs)
        elif exp == 'cross':
            run_cross(args.reps, args.jobs, args.score_only)
        elif exp == 'ped':
            run_ped(args.reps, args.jobs)
        elif exp == 'ev':
            run_ev(args.reps, args.jobs)
        elif exp == 'rob':
            run_rob(args.reps, args.jobs)
        elif exp == 'bound':
            run_bound()

        elapsed = time.time() - t0
        print(f'  Done in {elapsed:.0f}s ({elapsed/60:.1f} min)')


# =====================================================================
# Individual experiment runners
# =====================================================================

def run_corr(n_reps, n_jobs):
    from sim_corr import run_sim_corr
    raw, cov = run_sim_corr(n_reps=n_reps, n_jobs=n_jobs, verbose=True)
    raw.to_csv('results/corr_raw.csv', index=False)
    cov.to_csv('results/corr_coverage.csv', index=False)


def run_cross(n_reps, n_jobs, score_only):
    from sim_cross import run_sim_cross
    raw, cov = run_sim_cross(n_reps=n_reps, n_jobs=n_jobs, verbose=True)
    raw.to_csv('results/cross_raw.csv', index=False)
    cov.to_csv('results/cross_coverage.csv', index=False)


def run_ped(n_reps, n_jobs):
    from sim_pedagogical import run_pedagogical_coverage
    raw, cov = run_pedagogical_coverage(n_reps=n_reps, n_jobs=n_jobs)
    raw.to_csv('results/pedagogical_raw.csv', index=False)
    cov.to_csv('results/pedagogical_coverage.csv', index=False)


def run_ev(n_reps, n_jobs):
    from sim_exp_vs_obs import run_exp_vs_obs, compute_ev_coverage
    raw = run_exp_vs_obs(n_reps=n_reps, n_jobs=n_jobs)
    raw.to_csv('results/exp_vs_obs_raw.csv', index=False)
    cov = compute_ev_coverage(raw)
    cov.to_csv('results/exp_vs_obs_coverage.csv', index=False)


def run_rob(n_reps, n_jobs):
    from sim_robustness import run_robustness, compute_robustness_coverage
    raw = run_robustness(n_reps=n_reps, n_jobs=n_jobs)
    raw.to_csv('results/robustness_raw.csv', index=False)
    cov = compute_robustness_coverage(raw)
    cov.to_csv('results/robustness_coverage.csv', index=False)


def run_bound():
    from sim_bound import compute_bound_vs_coverage, bound_summary_table
    bd = compute_bound_vs_coverage()
    bound_summary_table(bd)
    bd.to_csv('results/bound_vs_coverage.csv', index=False)


def _plot_all():
    from plot_all import (plot_corr_results, plot_cross_results,
                           plot_pedagogical_results, plot_expected_vs_observed,
                           plot_robustness, plot_bound)

    files = {
        ('corr', 'corr_coverage.csv'): plot_corr_results,
        ('cross', 'cross_coverage.csv'): plot_cross_results,
        ('ped', 'pedagogical_coverage.csv'): plot_pedagogical_results,
        ('ev', 'exp_vs_obs_coverage.csv'): plot_expected_vs_observed,
        ('rob', 'robustness_coverage.csv'): plot_robustness,
        ('bound', 'bound_vs_coverage.csv'): plot_bound,
    }

    for (label, fname), plot_fn in files.items():
        path = os.path.join('results', fname)
        try:
            cov = pd.read_csv(path)
            plot_fn(cov, save_path=f'figures/fig_{label}.pdf')
            plot_fn(cov, save_path=f'figures/fig_{label}.png')
            print(f'{label} plot done')
        except FileNotFoundError:
            print(f'{label} skipped — no {path}')


if __name__ == '__main__':
    main()
