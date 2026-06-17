"""
Plotting functions for all simulation results.

Replicates the visual style of the paper's figures:
- Figure 2: Correlated random effects, coverage vs psi2
- Figure 3: Crossed random effects, coverage vs psi1 (=psi2)
- New pedagogical figures
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

# Publication-quality style
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'legend.fontsize': 11,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.figsize': (15, 5),
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

# Line types matching the paper
LINETYPE_MAP = {
    'RSCR': 'dashed',
    'PSCR': 'dotted',
    'LRT': 'solid',
    'WLD': 'dashdot',
}

COLOR_MAP = {
    'RSCR': '#1f77b4',   # blue
    'PSCR': '#ff7f0e',   # orange
    'LRT': '#2ca02c',    # green
    'WLD': '#d62728',    # red
}

STAT_LABELS = {
    'RSCR': 'Restricted Score',
    'PSCR': 'Profile Score',
    'LRT': 'Likelihood Ratio',
    'WLD': 'Wald',
}


def plot_corr_results(coverage_df, save_path=None):
    """
    Plot Figure 2: Correlated random effects coverage.

    Three panels: (a) large sample, (b) small sample, (c) many predictors.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.suptitle('Coverage with Independent Clusters and Correlated Random Effects',
                 fontsize=15, y=1.02)

    # (a) Large sample: m=500, p=2
    ax = axes[0]
    _plot_coverage_panel(coverage_df, ax,
                          n1=500, p=2, psi_col='psi2',
                          xlabel=r'$\psi_2$ (correlation)',
                          title='(a) Large sample (m=500, p=2)')
    ax.set_ylabel('Coverage')
    ax.set_ylim(0.925, 0.975)
    ax.axhline(y=0.95, color='gray', linestyle='--', linewidth=0.8)

    # (b) Small sample: m=20, p=2
    ax = axes[1]
    _plot_coverage_panel(coverage_df, ax,
                          n1=20, p=2, psi_col='psi2',
                          xlabel=r'$\psi_2$ (correlation)',
                          title='(b) Small sample (m=20, p=2)')
    ax.set_ylabel('')
    ax.axhline(y=0.95, color='gray', linestyle='--', linewidth=0.8)

    # (c) Many predictors: m=200, p=100
    # PSCR is off-scale (~0.4) — omitted from this panel as in the paper
    ax = axes[2]
    _plot_coverage_panel(coverage_df, ax,
                          n1=200, p=100, psi_col='psi2',
                          xlabel=r'$\psi_2$ (correlation)',
                          title='(c) Many predictors (m=200, p=100)',
                          skip_stats=['PSCR'])
    ax.set_ylabel('')
    ax.axhline(y=0.95, color='gray', linestyle='--', linewidth=0.8)

    # Single legend for all panels
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc='upper center', ncol=4,
                   bbox_to_anchor=(0.5, -0.02), frameon=False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


def plot_cross_results(coverage_df, save_path=None):
    """
    Plot Figure 3: Crossed random effects coverage.

    Three panels: (a) large n_min, (b) small n_min, (c) many predictors.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.suptitle('Coverage with Crossed Random Effects',
                 fontsize=15, y=1.02)

    # (a) Large n_min: n1=40, n2=40, p=2
    ax = axes[0]
    _plot_coverage_panel(coverage_df, ax,
                          n1=40, n2=40, p=2, psi_col='psi1',
                          xlabel=r'$\psi_1 = \psi_2$',
                          title='(a) Large n_min (40×40, p=2)')
    ax.set_ylabel('Coverage')
    ax.set_ylim(0.89, 1.01)
    ax.axhline(y=0.95, color='gray', linestyle='--', linewidth=0.8)

    # (b) Small n_min: n1=10, n2=10, p=2
    ax = axes[1]
    _plot_coverage_panel(coverage_df, ax,
                          n1=10, n2=10, p=2, psi_col='psi1',
                          xlabel=r'$\psi_1 = \psi_2$',
                          title='(b) Small n_min (10×10, p=2)')
    ax.set_ylabel('')
    ax.axhline(y=0.95, color='gray', linestyle='--', linewidth=0.8)

    # (c) Many predictors: n1=20, n2=20, p=80
    ax = axes[2]
    _plot_coverage_panel(coverage_df, ax,
                          n1=20, n2=20, p=80, psi_col='psi1',
                          xlabel=r'$\psi_1 = \psi_2$',
                          title='(c) Many predictors (20×20, p=80)')
    ax.set_ylabel('')
    ax.axhline(y=0.95, color='gray', linestyle='--', linewidth=0.8)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc='upper center', ncol=4,
                   bbox_to_anchor=(0.5, -0.02), frameon=False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


def plot_pedagogical_results(coverage_df, save_path=None):
    """
    Plot pedagogical experiment: coverage vs psi1 for different sample sizes.

    Shows how score method maintains near-nominal coverage even at boundary
    while Wald and LRT degrade.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.suptitle('Coverage vs Random Effect Variance for Different Sample Sizes',
                 fontsize=15, y=1.02)

    m_values = [30, 100, 200]
    for idx, m in enumerate(m_values):
        ax = axes[idx]
        subset = coverage_df[(coverage_df['n1'] == m) & (coverage_df['p'] == 2)]

        for stat in ['RSCR', 'LRT', 'WLD']:
            stat_data = subset[subset['stat'] == stat].sort_values('psi1')
            if len(stat_data) > 0:
                ax.plot(stat_data['psi1'], stat_data['coverage'],
                        linestyle=LINETYPE_MAP.get(stat, '-'),
                        color=COLOR_MAP.get(stat, 'black'),
                        label=STAT_LABELS.get(stat, stat),
                        linewidth=1.5)
                # Add ±2 SE band
                ax.fill_between(stat_data['psi1'],
                                stat_data['coverage'] - 2 * stat_data['se'],
                                np.minimum(stat_data['coverage'] + 2 * stat_data['se'], 1.0),
                                alpha=0.1, color=COLOR_MAP.get(stat, 'black'))

        ax.set_xlabel(r'$\psi_1$ (random effect variance)')
        if idx == 0:
            ax.set_ylabel('Coverage')
        ax.set_title(f'm = {m}')
        ax.axhline(y=0.95, color='gray', linestyle='--', linewidth=0.8,
                   label='Nominal 95%')
        ax.set_xscale('symlog', linthresh=0.01)
        ax.set_xlim(left=0)  # psi1 >= 0 is variance
        ax.legend(fontsize=9, loc='lower right')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


def plot_qq_results(emp_dist_dict, save_path=None):
    """
    Q-Q plot for test statistics at a given psi value.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    stats_list = [('PSCR', 'Score'), ('WLD', 'Wald'), ('LRT', 'LRT')]

    for idx, (stat_key, stat_label) in enumerate(stats_list):
        ax = axes[idx]
        chi_q = emp_dist_dict['chi2_q']
        emp_q = emp_dist_dict.get(f'{stat_key}_q', np.full_like(chi_q, np.nan))

        max_val = np.nanmax([np.nanmax(chi_q), np.nanmax(emp_q)])
        ax.plot(chi_q, emp_q, 'o', markersize=3, alpha=0.5,
                color=COLOR_MAP.get(stat_key, 'black'))
        ax.plot([0, max_val], [0, max_val], 'r-', linewidth=0.8,
                label=r'$y=x$ (ideal $\chi^2$)')
        ax.set_xlabel(r'$\chi^2$ quantile')
        ax.set_ylabel('Empirical quantile')
        ax.set_title(stat_label)
        ax.legend(fontsize=9)

    plt.suptitle('Q-Q Plots: Test Statistics vs χ²', fontsize=14, y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


def plot_expected_vs_observed(ev_cov_df, save_path=None):
    """
    Compare score statistic coverage using expected vs observed information.

    Parameters
    ----------
    ev_cov_df : DataFrame from sim_exp_vs_obs.compute_ev_coverage()
        Columns: n1, psi1, stat, info_type, coverage, se
    """
    import matplotlib.ticker as ticker

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.suptitle('Score Statistic Coverage: Expected vs Observed Information',
                 fontsize=15, y=1.02)

    m_values = [30, 100, 200]
    for idx, m in enumerate(m_values):
        ax = axes[idx]
        sub = ev_cov_df[(ev_cov_df['n1'] == m) & (ev_cov_df['stat'] == 'RSCR')]

        for info_type, ls in [('expected', '-'), ('observed', '--')]:
            data = sub[sub['info_type'] == info_type].sort_values('psi1')
            if len(data) > 0:
                ax.plot(data['psi1'], data['coverage'],
                        linestyle=ls, linewidth=1.5,
                        label=f'I_{{{info_type[:3]}}}')
                ax.fill_between(data['psi1'],
                                data['coverage'] - 2 * data['se'],
                                np.minimum(data['coverage'] + 2 * data['se'], 1.0),
                                alpha=0.1)

        ax.set_xlabel(r'$\psi_1$ (random effect variance)')
        if idx == 0:
            ax.set_ylabel('RSCR Coverage')
        ax.set_title(f'm = {m}')
        ax.axhline(y=0.95, color='gray', linestyle='--', linewidth=0.8,
                   label='Nominal 95%')
        ax.set_xscale('symlog', linthresh=0.01)
        ax.set_xlim(left=0)
        tick_locs = [0, 0.01, 0.1, 0.5, 1.0, 2.0]
        ax.set_xticks(tick_locs)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(
            lambda v, _: f'{v:.0f}' if v >= 1 else (f'{v:.2f}' if v >= 0.01 else '0')
        ))
        ax.legend(fontsize=9, loc='upper left')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


# -----------------------------------------------------------------------
# Helper: plot one panel
# -----------------------------------------------------------------------

def _plot_coverage_panel(df, ax, n1, p, psi_col='psi1', n2=None,
                          model_type=None, xlabel='', title='',
                          skip_stats=None):
    """Plot coverage curves for one simulation setting panel."""
    if skip_stats is None:
        skip_stats = []

    # Filter
    mask = (df['n1'] == n1) & (df['p'] == p)
    if n2 is not None:
        mask &= (df['n2'] == n2)
    if model_type is not None:
        mask &= (df['model_type'] == model_type)
    subset = df[mask]

    if len(subset) == 0:
        ax.set_title(title + ' (no data)')
        return

    for stat in ['RSCR', 'PSCR', 'LRT', 'WLD']:
        if stat in skip_stats:
            continue
        stat_data = subset[subset['stat'] == stat].sort_values(psi_col)
        if len(stat_data) > 0:
            ax.plot(stat_data[psi_col], stat_data['coverage'],
                    linestyle=LINETYPE_MAP.get(stat, '-'),
                    color=COLOR_MAP.get(stat, 'black'),
                    label=STAT_LABELS.get(stat, stat),
                    linewidth=1.5)
            # ±2 SE band
            if stat_data['se'].notna().any():
                ax.fill_between(stat_data[psi_col],
                                stat_data['coverage'] - 2 * stat_data['se'],
                                np.minimum(stat_data['coverage'] + 2 * stat_data['se'], 1.0),
                                alpha=0.1, color=COLOR_MAP.get(stat, 'black'))

    ax.set_xlabel(xlabel)
    ax.set_title(title)


# =========================================================================
# Generate all figures
# =========================================================================

def generate_all_figures(corr_coverage, cross_coverage, pedagogical_coverage,
                          emp_dist, ev_raw, output_dir='./figures/'):
    """Generate all figures and save to output_dir."""
    import os
    os.makedirs(output_dir, exist_ok=True)

    print("Generating figures...")

    plot_corr_results(corr_coverage,
                       save_path=os.path.join(output_dir, 'fig_corr.pdf'))
    plot_corr_results(corr_coverage,
                       save_path=os.path.join(output_dir, 'fig_corr.png'))

    plot_cross_results(cross_coverage,
                        save_path=os.path.join(output_dir, 'fig_cross.pdf'))
    plot_cross_results(cross_coverage,
                        save_path=os.path.join(output_dir, 'fig_cross.png'))

    if pedagogical_coverage is not None and len(pedagogical_coverage) > 0:
        plot_pedagogical_results(pedagogical_coverage,
                                  save_path=os.path.join(output_dir, 'fig_pedagogical.pdf'))
        plot_pedagogical_results(pedagogical_coverage,
                                  save_path=os.path.join(output_dir, 'fig_pedagogical.png'))

    if emp_dist is not None:
        plot_qq_results(emp_dist,
                         save_path=os.path.join(output_dir, 'fig_qq.pdf'))
        plot_qq_results(emp_dist,
                         save_path=os.path.join(output_dir, 'fig_qq.png'))

    if ev_raw is not None and len(ev_raw) > 0:
        plot_expected_vs_observed(ev_raw,
                                   save_path=os.path.join(output_dir, 'fig_exp_vs_obs.pdf'))
        plot_expected_vs_observed(ev_raw,
                                   save_path=os.path.join(output_dir, 'fig_exp_vs_obs.png'))

    print(f"All figures saved to {output_dir}")


if __name__ == "__main__":
    import os
    os.makedirs('./figures/', exist_ok=True)

    # Test with dummy data
    print("Creating test plots with dummy data...")

    # Create dummy coverage data
    dummy = []
    for model_type in ['corr', 'cross']:
        r = 4 if model_type == 'corr' else 3
        for n1, n2, p, label in [(500, 3, 2, 'large'), (20, 3, 2, 'small'),
                                   (200, 3, 100, 'manypred')]:
            if model_type == 'cross':
                n1, n2 = {500: (40, 40), 20: (10, 10), 200: (20, 20)}[n1]
            for psi_val in np.linspace(0.0, 0.5, 10):
                for stat in ['RSCR', 'PSCR', 'LRT', 'WLD']:
                    base_cov = 0.95 if stat == 'RSCR' else (0.93 if stat == 'LRT' else 0.90)
                    dummy.append({
                        'model_type': model_type,
                        'n1': n1, 'n2': n2, 'p': p,
                        'psi1': psi_val, 'psi2': psi_val,
                        'psi3': psi_val, 'psi4': psi_val,
                        'stat': stat,
                        'coverage': base_cov + 0.02 * np.sin(psi_val * 10),
                        'se': 0.01,
                    })
    dummy_df = pd.DataFrame(dummy)

    plot_corr_results(dummy_df[dummy_df['model_type'] == 'corr'],
                       save_path='./figures/test_corr.png')
    plot_cross_results(dummy_df[dummy_df['model_type'] == 'cross'],
                        save_path='./figures/test_cross.png')

    # Dummy Q-Q
    emp_dummy = {
        'chi2_q': np.linspace(0, 15, 99),
        'PSCR_q': np.linspace(0, 15, 99) + np.random.randn(99) * 0.5,
        'WLD_q': np.linspace(0.5, 20, 99) + np.random.randn(99) * 2,
        'LRT_q': np.linspace(0.2, 18, 99) + np.random.randn(99) * 1.5,
    }
    plot_qq_results(emp_dummy, save_path='./figures/test_qq.png')

    print("Test plots generated successfully.")
    print("Run full simulations and call generate_all_figures() for real plots.")


# =========================================================================
# Robustness (non-normal errors)
# =========================================================================

def plot_robustness(rob_cov_df, save_path=None):
    """
    Compare coverage under normal, t5, t3 errors.

    Parameters
    ----------
    rob_cov_df : DataFrame from sim_robustness.compute_robustness_coverage()
    """
    import matplotlib.ticker as ticker

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.suptitle('Coverage Under Non-Normal Errors (RSCR statistic)',
                 fontsize=15, y=1.02)

    m_values = [30, 100, 200]
    linestyle_map = {'normal': '-', 't5': '--', 't3': ':'}
    color_map = {'normal': '#1f77b4', 't5': '#ff7f0e', 't3': '#d62728'}

    for idx, m in enumerate(m_values):
        ax = axes[idx]
        sub = rob_cov_df[(rob_cov_df['n1'] == m) & (rob_cov_df['stat'] == 'RSCR')]

        for dist, ls in linestyle_map.items():
            data = sub[sub['error_dist'] == dist].sort_values('psi1')
            if len(data) > 0:
                ax.plot(data['psi1'], data['coverage'],
                        linestyle=ls, color=color_map[dist],
                        label=dist, linewidth=1.5)
                ax.fill_between(data['psi1'],
                                data['coverage'] - 2 * data['se'],
                                np.minimum(data['coverage'] + 2 * data['se'], 1.0),
                                alpha=0.08, color=color_map[dist])

        ax.set_xlabel(r'$\psi_1$')
        if idx == 0:
            ax.set_ylabel('RSCR Coverage')
        ax.set_title(f'm = {m}')
        ax.axhline(y=0.95, color='gray', linestyle='--', linewidth=0.8)
        ax.set_xscale('symlog', linthresh=0.01)
        ax.set_xlim(left=0)
        tick_locs = [0, 0.01, 0.1, 0.5, 1.0, 2.0]
        ax.set_xticks(tick_locs)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(
            lambda v, _: f'{v:.0f}' if v >= 1 else (f'{v:.2f}' if v >= 0.01 else '0')
        ))
        ax.legend(fontsize=9, loc='upper left')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


# =========================================================================
# Bound visualization
# =========================================================================

def plot_bound(bound_df, save_path=None):
    """
    Plot bound vs absolute coverage deviation for RSCR and WLD.

    Parameters
    ----------
    bound_df : DataFrame from sim_bound.compute_bound_vs_coverage()
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    fig.suptitle("Lemma 5 Bound vs Empirical Coverage Deviation",
                 fontsize=15, y=1.02)

    # Left: RSCR — deviation vs bound
    ax = axes[0]
    rscr = bound_df[bound_df['stat'] == 'RSCR']
    for m, marker in [(30, 'o'), (100, 's'), (200, '^')]:
        sub = rscr[rscr['n1'] == m]
        ax.scatter(sub['bound'], sub['abs_deviation'],
                   marker=marker, alpha=0.6, s=20, label=f'm={m}')
    ax.plot([0, max(rscr['bound'])], [0, max(rscr['bound'])],
            'k--', linewidth=0.8, label='|Δ| = bound')
    ax.set_xlabel('Bound a(v,ψ)')
    ax.set_ylabel('|Coverage − 0.95|')
    ax.set_title('RSCR')
    ax.legend(fontsize=9)

    # Right: WLD — deviation vs bound (expect violations)
    ax = axes[1]
    wld = bound_df[bound_df['stat'] == 'WLD']
    for m, marker in [(30, 'o'), (100, 's'), (200, '^')]:
        sub = wld[wld['n1'] == m]
        ax.scatter(sub['bound'], sub['abs_deviation'],
                   marker=marker, alpha=0.6, s=20, label=f'm={m}')
    ax.plot([0, max(wld['bound'])], [0, max(wld['bound'])],
            'k--', linewidth=0.8, label='|Δ| = bound')
    ax.set_xlabel('Bound a(v,ψ)')
    ax.set_ylabel('|Coverage − 0.95|')
    ax.set_title('Wald')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()
