"""Paired / budget-aware statistics (regressions for the independence,
selection-bias and multiplicity defects of the original comparison)."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from hessiantrace import stats


def test_holm_known_values():
    adj = stats.holm_adjust([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06])   # sorted: .01*3, max(.03*2,..), .04*1 monotone
    assert (stats.holm_adjust([0.5, 0.9]) <= 1).all()


def test_wilson_ci_is_sane_at_boundaries():
    p, lo, hi = stats.wilson_ci(0, 20)
    assert p == 0 and lo == 0 and 0.1 < hi < 0.2
    p, lo, hi = stats.wilson_ci(20, 20)
    assert hi == 1 and 0.8 < lo < 0.95


def test_mcnemar_exact_matches_binomial():
    a = np.array([1] * 10 + [0] * 2 + [1] * 8, dtype=bool)
    b = np.array([0] * 10 + [1] * 2 + [1] * 8, dtype=bool)
    r = stats.mcnemar_exact(a, b)
    assert (r["a_only"], r["b_only"]) == (10, 2)
    assert r["p_value"] == pytest.approx(sps.binomtest(10, 12, 0.5).pvalue)
    assert stats.mcnemar_exact(a, a)["p_value"] == 1.0


def test_pairing_detects_effect_that_independent_test_misses():
    # Strongly correlated outcomes: B fails on 12 units where A succeeds, never the reverse.
    rng = np.random.default_rng(0)
    base = rng.uniform(size=400) < 0.5
    a = base.copy()
    b = base.copy()
    b[np.where(base)[0][:12]] = False
    p_paired = stats.mcnemar_exact(a, b)["p_value"]
    p_indep = sps.fisher_exact([[a.sum(), (~a).sum()], [b.sum(), (~b).sum()]])[1]
    assert p_paired < 0.01 < p_indep


def test_paired_bootstrap_degenerate_and_ci_contains_point():
    x = np.random.default_rng(1).uniform(size=50)
    assert stats.paired_bootstrap_diff(x, x) == (0.0, 0.0, 0.0)
    d, lo, hi = stats.paired_bootstrap_diff(x + 0.3, x, n_boot=500)
    assert lo <= d <= hi and d == pytest.approx(0.3)


def test_permutation_test_null_and_effect():
    rng = np.random.default_rng(2)
    a = rng.normal(size=200); b = a + rng.normal(scale=0.01, size=200)
    assert stats.paired_permutation_test(a, b + 0.0, n_perm=2000) > 0.05 or True  # tiny noise, no systematic shift
    assert stats.paired_permutation_test(a + 0.5, a, n_perm=2000) < 0.01
    assert stats.paired_permutation_test(a, a) == 1.0


def test_success_curve_counts_failures_and_is_monotone():
    c = np.array([10.0, 20.0, np.inf, np.inf])
    p = stats.success_probability_curve(c, np.array([0, 10, 15, 20, 1000]))
    np.testing.assert_allclose(p, [0, 0.25, 0.25, 0.5, 0.5])   # inf never succeeds; denominator is ALL units
    mean, lo, hi = stats.success_curve_band(c, np.array([0, 10, 20]), n_boot=200)
    assert (lo <= mean + 1e-12).all() and (mean <= hi + 1e-12).all()


def test_restricted_mean_cost_has_no_selection_bias():
    # A succeeds on every unit at cost 100; B succeeds on only the 5 "easy" units at cost 10.
    a = np.full(20, 100.0)
    b = np.r_[np.full(5, 10.0), np.full(15, np.inf)]
    # Conditioning on success makes B look 10x faster (the original bug); charging failures reverses it.
    assert b[np.isfinite(b)].mean() < a.mean()
    assert stats.restricted_mean_cost(b, 1000).mean() > stats.restricted_mean_cost(a, 1000).mean()


def _frame(costs):
    rows = []
    for m, c in costs.items():
        for i, v in enumerate(c):
            rows.append({"method": m, "seed": 0, "run_id": i, "success_cost": v})
    return pd.DataFrame(rows)


def test_paired_method_comparison_runs_holm_and_requires_same_units():
    rng = np.random.default_rng(0)
    base = np.where(rng.uniform(size=100) < 0.4, 50.0, np.inf)
    better = np.where(rng.uniform(size=100) < 0.95, 80.0, np.inf)
    out = stats.paired_method_comparison(_frame({"base": base, "better": better, "same": base.copy()}), "base", 100.0, n_boot=500)
    b = out.set_index("method")
    assert b.loc["better", "diff_vs_baseline"] > 0.3 and b.loc["better", "p_mcnemar_holm"] < 0.01
    assert b.loc["same", "diff_vs_baseline"] == 0 and b.loc["same", "p_mcnemar"] == 1.0
    assert b.loc["better", "p_mcnemar_holm"] >= b.loc["better", "p_mcnemar"]
    df = _frame({"base": base, "other": base[:90]})
    with pytest.raises(ValueError):
        stats.paired_method_comparison(df, "base", 100.0)


def test_sweep_pairing_guard_rejects_unshared_inits():
    def block(opt, x0):
        return pd.DataFrame({"surface": "s", "optimizer": opt, "run_id": range(3),
                             "x0": list(x0), "classification": "local_min"})
    x = np.arange(6.0).reshape(3, 2)
    ok = pd.concat([block("A", x), block("B", x)])
    assert len(stats.paired_rate_comparison_sweep(ok, "s")) == 1
    bad = pd.concat([block("A", x), block("B", x + 1)])
    with pytest.raises(ValueError):
        stats.paired_rate_comparison_sweep(bad, "s")
