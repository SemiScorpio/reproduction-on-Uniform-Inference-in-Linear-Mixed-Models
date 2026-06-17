#!/usr/bin/env python3
"""Regenerate all figures from saved simulation results."""
import sys
sys.path.insert(0, '.')
import pandas as pd
from plot_all import (plot_corr_results, plot_cross_results,
                       plot_pedagogical_results, plot_expected_vs_observed,
                       plot_robustness, plot_bound)

# ---- Fig 2: Correlated random effects ----
cov_corr = pd.read_csv('results/corr_coverage.csv')
plot_corr_results(cov_corr, save_path='figures/fig_corr.pdf')
plot_corr_results(cov_corr, save_path='figures/fig_corr.png')
print('Fig 2 (corr) done')

# ---- Fig 3: Crossed random effects ----
try:
    cov_cross = pd.read_csv('results/cross_coverage.csv')
    plot_cross_results(cov_cross, save_path='figures/fig_cross.pdf')
    plot_cross_results(cov_cross, save_path='figures/fig_cross.png')
    print('Fig 3 (cross) done')
except FileNotFoundError:
    print('Fig 3 (cross) skipped — no data yet')

# ---- Pedagogical ----
try:
    cov_ped = pd.read_csv('results/pedagogical_coverage.csv')
    plot_pedagogical_results(cov_ped, save_path='figures/fig_pedagogical.pdf')
    plot_pedagogical_results(cov_ped, save_path='figures/fig_pedagogical.png')
    print('Pedagogical done')
except FileNotFoundError:
    print('Pedagogical skipped')

# ---- Expected vs Observed ----
try:
    cov_ev = pd.read_csv('results/exp_vs_obs_coverage.csv')
    plot_expected_vs_observed(cov_ev, save_path='figures/fig_exp_vs_obs.pdf')
    plot_expected_vs_observed(cov_ev, save_path='figures/fig_exp_vs_obs.png')
    print('Exp vs Obs done')
except FileNotFoundError:
    print('Exp vs Obs skipped')

# ---- Robustness (non-normal errors) ----
try:
    cov_rob = pd.read_csv('results/robustness_coverage.csv')
    plot_robustness(cov_rob, save_path='figures/fig_robustness.pdf')
    plot_robustness(cov_rob, save_path='figures/fig_robustness.png')
    print('Robustness done')
except FileNotFoundError:
    print('Robustness skipped')

# ---- Bound visualization ----
try:
    bd = pd.read_csv('results/bound_vs_coverage.csv')
    plot_bound(bd, save_path='figures/fig_bound.pdf')
    plot_bound(bd, save_path='figures/fig_bound.png')
    print('Bound done')
except FileNotFoundError:
    print('Bound skipped — run: python run_single.py bound')
