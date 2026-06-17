"""
Lemma 5 / Theorem 3 bound visualization.

Computes the uniform bound a(v,psi) from Theorem 3 for the pedagogical model
(single variance component) and compares it to empirical coverage deviation.

For the pedagogical model (indep, psi = [psi1, 0, 1]):
  - psi_{-r} = [psi1, 0], psi_r = 1
  - Z = [Z1, Z2] where Z1 = 1_{ni} ⊗ I_m (random intercept)
  - c3 = sqrt(2) * c2 where c2 ≈ 1 (standardized)
  - ∥psi_{-r}∥/psi_r = sqrt(psi1² + 0²) / 1 = psi1
  - a(v,psi) ≤ c3 * m^{-1/2} * (1 + psi1)

By Lemma 5, if a < 1/sqrt(8) ≈ 0.35, then |g(t;v,psi) - φ(t)| ≤ const * a,
so the coverage deviation should be roughly proportional to the bound.

No new simulation needed — uses existing pedagogical_coverage.csv.
"""

import numpy as np
import pandas as pd


def compute_bound(m, psi1, model_type="indep"):
    """
    Compute bound a(v,psi) from Theorem 3 for the pedagogical model.

    For the simplified model:
      a ≤ c3 * m^{-1/2} * (1 + ∥psi_{-r}∥ / psi_r)

    where:
      - c3 ≈ sqrt(2) (for balanced design with standardized Z_i)
      - psi_{-r} = [psi1, 0] for indep with psi2=0
      - psi_r = 1 (error variance fixed at 1)
    """
    c3 = np.sqrt(2)  # from Theorem 3, Zi = Z1 for all i case
    psi_norm = np.sqrt(psi1**2)  # ∥psi_{-r}∥ = |psi1| since psi2=0
    bound = c3 * m**(-0.5) * (1 + psi_norm / 1.0)
    return bound


def compute_bound_vs_coverage(ped_cov_path='results/pedagogical_coverage.csv'):
    """
    Load pedagogical coverage data and compute bound for each (m, psi1).

    Returns DataFrame with columns: n1, psi1, stat, coverage, bound, deviation
    """
    cov = pd.read_csv(ped_cov_path)

    rows = []
    for _, row in cov.iterrows():
        m = int(row['n1'])
        psi1 = row['psi1']
        stat = row['stat']
        coverage = row['coverage']
        se = row['se']

        bound = compute_bound(m, psi1)

        # Coverage deviation from nominal
        deviation = coverage - 0.95

        rows.append({
            'n1': m, 'psi1': psi1, 'stat': stat,
            'coverage': coverage, 'se': se,
            'bound': bound, 'deviation': deviation,
            'abs_deviation': abs(deviation),
        })

    return pd.DataFrame(rows)


def bound_summary_table(bound_df):
    """Print a summary of bound vs coverage deviation."""
    print("\n=== Bound vs Coverage Deviation ===")
    print(f"{'m':>5s} {'psi1_range':>15s} {'bound_range':>15s} {'RSCR max|Δ|':>12s} {'WLD max|Δ|':>12s}")
    print("-" * 60)

    for m in sorted(bound_df['n1'].unique()):
        sub = bound_df[bound_df['n1'] == m]
        b_min, b_max = sub['bound'].min(), sub['bound'].max()

        rscr_dev = sub[sub['stat'] == 'RSCR']['abs_deviation'].max()
        wld_dev = sub[sub['stat'] == 'WLD']['abs_deviation'].max()

        psi_min, psi_max = sub['psi1'].min(), sub['psi1'].max()
        print(f"  {m:3d}  [{psi_min:.4f}, {psi_max:.2f}]  [{b_min:.4f}, {b_max:.4f}]  "
              f"  {rscr_dev:.4f}        {wld_dev:.4f}")

    # Check if bound controls RSCR deviation
    rscr_controlled = (bound_df[bound_df['stat'] == 'RSCR']['abs_deviation'] <
                       bound_df[bound_df['stat'] == 'RSCR']['bound']).mean()
    print(f"\n  Fraction of RSCR points where |deviation| < bound: {rscr_controlled:.2%}")


if __name__ == "__main__":
    print("Bound visualization for pedagogical model")
    print("=" * 50)

    # Compute bound and compare
    bd = compute_bound_vs_coverage()
    bound_summary_table(bd)

    # Show a few specific points
    print("\n--- Example: m=30 near boundary ---")
    sub = bd[(bd['n1'] == 30) & (bd['psi1'] < 0.02) & (bd['stat'] == 'RSCR')]
    for _, row in sub.iterrows():
        print(f"  psi1={row['psi1']:.4f}  bound={row['bound']:.4f}  "
              f"coverage={row['coverage']:.3f}  |Δ|={row['abs_deviation']:.4f}  "
              f"{'✓' if row['abs_deviation'] < row['bound'] else '✗'}")

    bd.to_csv('results/bound_vs_coverage.csv', index=False)
    print("\nSaved: results/bound_vs_coverage.csv")
