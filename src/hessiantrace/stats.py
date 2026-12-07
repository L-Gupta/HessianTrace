"""Statistical comparison across optimizers: convergence-rate summaries,
bootstrap confidence intervals, and pairwise significance tests on
steps-to-converge.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from .hessian import CLASS_MIN


def bootstrap_ci(
    data: np.ndarray,
    stat_fn=np.mean,
    n_boot: int = 10_000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI. Returns (point_estimate, low, high)."""
    data = np.asarray(data)
    point = stat_fn(data)
    if len(data) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boot_stats = np.empty(n_boot)
    n = len(data)
    for b in range(n_boot):
        sample = data[rng.integers(0, n, size=n)]
        boot_stats[b] = stat_fn(sample)
    alpha = (1.0 - ci) / 2.0
    low, high = np.quantile(boot_stats, [alpha, 1.0 - alpha])
    return float(point), float(low), float(high)


def convergence_summary(classified: pd.DataFrame, ci: float = 0.95, n_boot: int = 5000) -> pd.DataFrame:
    """Per (surface, optimizer): rate of landing at each stationary-point
    type (with bootstrap CI on the local-min rate), plus steps-to-converge
    stats restricted to runs that actually reached a genuine local min.
    """
    rows = []
    for (surface, optimizer), group in classified.groupby(["surface", "optimizer"]):
        n = len(group)
        is_min = (group["classification"] == CLASS_MIN).to_numpy()
        rate, lo, hi = bootstrap_ci(is_min.astype(float), np.mean, n_boot=n_boot, ci=ci, seed=0)

        # steps_to_converge is only an observation when the first-order event
        # actually occurred; otherwise it is the censoring value max_steps.
        # Averaging censored values in (as before) mixes "took 3000 steps"
        # with "never converged".
        is_conv = group["converged"].to_numpy(dtype=bool) if "converged" in group else np.ones(n, bool)
        min_steps = group.loc[(group["classification"] == CLASS_MIN).to_numpy() & is_conv, "steps_to_converge"]
        rows.append(
            {
                "surface": surface,
                "optimizer": optimizer,
                "n_runs": n,
                "local_min_rate": rate,
                "local_min_rate_ci_low": lo,
                "local_min_rate_ci_high": hi,
                "saddle_rate": float((group["classification"] == "saddle").mean()),
                "local_max_rate": float((group["classification"] == "local_max").mean()),
                "degenerate_rate": float((group["classification"] == "degenerate").mean()),
                "not_converged_rate": float((group["classification"] == "not_converged").mean()),
                "first_order_event_rate": float(is_conv.mean()),
                "min_without_event_rate": float((is_min & ~is_conv).mean()),
                "mean_steps_to_min": float(min_steps.mean()) if len(min_steps) else float("nan"),
                "median_steps_to_min": float(min_steps.median()) if len(min_steps) else float("nan"),
                "std_steps_to_min": float(min_steps.std()) if len(min_steps) > 1 else float("nan"),
            }
        )
    return pd.DataFrame(rows).sort_values(["surface", "optimizer"]).reset_index(drop=True)


def pairwise_steps_ttest(
    classified: pd.DataFrame, surface: str, only_local_min: bool = True
) -> pd.DataFrame:
    """Welch's t-test on steps-to-converge between every pair of optimizers
    for a given surface, restricted (by default) to runs that landed at a
    genuine local minimum -- comparing "speed to the right answer" rather
    than mixing in saddle-trapped runs.

    CAUTION (kept for backward compatibility; prefer the paired,
    budget-aware tools below): (1) all optimizers start from the *same*
    initializations, so the samples are paired, not independent -- Welch's
    test ignores that; (2) conditioning on "reached a local min" compares
    different subsets of initializations per optimizer (selection bias: a
    slow optimizer that only succeeds from easy starts looks fast); (3) no
    multiplicity correction across the C(k,2) pairs.
    """
    sub = classified[classified["surface"] == surface]
    if only_local_min:
        sub = sub[sub["classification"] == CLASS_MIN]

    rows = []
    optimizers = sorted(sub["optimizer"].unique())
    for a, b in combinations(optimizers, 2):
        steps_a = sub.loc[sub["optimizer"] == a, "steps_to_converge"].to_numpy(dtype=float)
        steps_b = sub.loc[sub["optimizer"] == b, "steps_to_converge"].to_numpy(dtype=float)
        if len(steps_a) < 2 or len(steps_b) < 2:
            t_stat, p_value = float("nan"), float("nan")
        else:
            t_stat, p_value = scipy_stats.ttest_ind(steps_a, steps_b, equal_var=False)
        rows.append(
            {
                "surface": surface,
                "optimizer_a": a,
                "optimizer_b": b,
                "n_a": len(steps_a),
                "n_b": len(steps_b),
                "mean_a": float(np.mean(steps_a)) if len(steps_a) else float("nan"),
                "mean_b": float(np.mean(steps_b)) if len(steps_b) else float("nan"),
                "t_stat": float(t_stat),
                "p_value": float(p_value),
                "significant_p05": bool(p_value < 0.05) if not np.isnan(p_value) else False,
            }
        )
    return pd.DataFrame(rows)


def pairwise_rate_diff_ci(
    classified: pd.DataFrame,
    surface: str,
    ci: float = 0.95,
    n_boot: int = 5000,
    seed: int = 0,
) -> pd.DataFrame:
    """Bootstrap CI on the difference in local-min rate between every pair
    of optimizers for a given surface. A CI that excludes 0 indicates a
    significant difference in reliability (not just speed).
    """
    sub = classified[classified["surface"] == surface]
    optimizers = sorted(sub["optimizer"].unique())
    rng = np.random.default_rng(seed)

    rows = []
    for a, b in combinations(optimizers, 2):
        is_min_a = (sub.loc[sub["optimizer"] == a, "classification"] == CLASS_MIN).to_numpy()
        is_min_b = (sub.loc[sub["optimizer"] == b, "classification"] == CLASS_MIN).to_numpy()
        na, nb = len(is_min_a), len(is_min_b)
        diffs = np.empty(n_boot)
        for i in range(n_boot):
            sa = is_min_a[rng.integers(0, na, size=na)].mean() if na else np.nan
            sb = is_min_b[rng.integers(0, nb, size=nb)].mean() if nb else np.nan
            diffs[i] = sa - sb
        point = is_min_a.mean() - is_min_b.mean()
        alpha = (1.0 - ci) / 2.0
        lo, hi = np.quantile(diffs, [alpha, 1.0 - alpha])
        rows.append(
            {
                "surface": surface,
                "optimizer_a": a,
                "optimizer_b": b,
                "rate_diff": float(point),
                "ci_low": float(lo),
                "ci_high": float(hi),
                "significant": bool(lo > 0 or hi < 0),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Paired, selection-bias-free, budget-aware comparison tools
# ---------------------------------------------------------------------------
#
# Unit of analysis: one initialization (shared by every method). For each
# unit and method we have a *success cost* c (budget at which the method
# declared termination at a certified approximate SOSP) or +inf if it never
# did. Everything below is computed on all units -- failures are never
# dropped -- so there is no conditioning on success.


def holm_adjust(p_values) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values (controls FWER, no
    independence assumption)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def wilson_ci(k: int, n: int, ci: float = 0.95) -> tuple[float, float, float]:
    """Wilson score interval for a binomial proportion (behaves at 0 and 1,
    unlike the percentile bootstrap, which collapses to a point there)."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    z = scipy_stats.norm.ppf(0.5 + ci / 2.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(p), float(max(0.0, centre - half)), float(min(1.0, centre + half))


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """Exact (binomial) McNemar test for paired binary outcomes. Only
    discordant pairs carry information: under H0 each discordant pair
    favors either method with probability 1/2."""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    n_a_only = int(np.sum(a & ~b))
    n_b_only = int(np.sum(~a & b))
    n_disc = n_a_only + n_b_only
    p = 1.0 if n_disc == 0 else float(scipy_stats.binomtest(n_a_only, n_disc, 0.5).pvalue)
    return {"a_only": n_a_only, "b_only": n_b_only, "p_value": p}


def paired_bootstrap_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, ci: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """Percentile bootstrap CI for mean(a - b), resampling *units* jointly
    so the pairing (shared initializations) is preserved. Works for binary
    outcomes (rate difference) and for budget-censored costs."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(boots, [alpha, 1 - alpha])
    return float(d.mean()), float(lo), float(hi)


def paired_permutation_test(
    a: np.ndarray, b: np.ndarray, n_perm: int = 20_000, seed: int = 0
) -> float:
    """Two-sided paired sign-flip permutation test on mean(a - b). Under
    H0 (exchangeable within a pair) each paired difference's sign is
    arbitrary. Monte-Carlo p-value with the +1 correction (never 0)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs(d.sum())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    perm = np.abs((signs * d).sum(axis=1))  # einsum-free; avoids spurious BLAS warnings
    return float((1 + np.sum(perm >= obs - 1e-12)) / (n_perm + 1))


def success_probability_curve(success_cost: np.ndarray, budgets: np.ndarray) -> np.ndarray:
    """P(success within budget B) = fraction of units with success_cost <= B.
    Failures (+inf) and runs that exhaust the budget count as not-yet
    successful at every B -- the empirical cumulative incidence function."""
    c = np.asarray(success_cost, dtype=float)
    return np.array([(c <= b).mean() for b in budgets])


def success_curve_band(
    success_cost: np.ndarray, budgets: np.ndarray, n_boot: int = 2000, ci: float = 0.95, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pointwise bootstrap band (over units) for the success curve."""
    c = np.asarray(success_cost, dtype=float)
    n = len(c)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    curves = np.stack([(c[idx] <= b).mean(axis=1) for b in budgets], axis=1)
    alpha = (1 - ci) / 2
    return (
        success_probability_curve(c, budgets),
        np.quantile(curves, alpha, axis=0),
        np.quantile(curves, 1 - alpha, axis=0),
    )


def restricted_mean_cost(success_cost: np.ndarray, budget: float) -> np.ndarray:
    """Per-unit min(cost, budget): failures are charged the full budget.
    Its mean is a selection-bias-free "speed" summary (restricted mean
    time-to-success); the paired difference of two such vectors is
    comparable across methods even when their success sets differ."""
    return np.minimum(np.asarray(success_cost, dtype=float), budget)


def paired_method_comparison(
    df: pd.DataFrame,
    baseline: str,
    budget: float,
    unit_cols: tuple[str, ...] = ("seed", "run_id"),
    method_col: str = "method",
    n_boot: int = 10_000,
    seed: int = 0,
) -> pd.DataFrame:
    """Compare every method against ``baseline`` on shared units.

    For each method: success rate at ``budget`` with a Wilson CI, paired
    rate difference with a paired-bootstrap CI, exact McNemar p-value,
    sign-flip permutation p-value on the restricted-mean-cost difference,
    and Holm-adjusted p-values across the family of method-vs-baseline
    comparisons. Methods must cover the same units (checked).
    """
    wide = df.pivot(index=list(unit_cols), columns=method_col, values="success_cost")
    if wide.isna().any().any():
        raise ValueError("methods do not share the same set of units; cannot pair")
    base_ok = (wide[baseline] <= budget).to_numpy()
    base_rm = restricted_mean_cost(wide[baseline].to_numpy(), budget)
    rows = []
    for m in wide.columns:
        ok = (wide[m] <= budget).to_numpy()
        rm = restricted_mean_cost(wide[m].to_numpy(), budget)
        p, lo, hi = wilson_ci(int(ok.sum()), len(ok))
        d, dlo, dhi = paired_bootstrap_diff(ok, base_ok, n_boot=n_boot, seed=seed)
        mc = mcnemar_exact(ok, base_ok)
        rd, rlo, rhi = paired_bootstrap_diff(rm, base_rm, n_boot=n_boot, seed=seed)
        rows.append(
            {
                "method": m, "n_units": len(ok), "budget": budget,
                "success_rate": p, "success_ci_low": lo, "success_ci_high": hi,
                "diff_vs_baseline": d, "diff_ci_low": dlo, "diff_ci_high": dhi,
                "only_this": mc["a_only"], "only_baseline": mc["b_only"],
                "p_mcnemar": mc["p_value"] if m != baseline else float("nan"),
                "restricted_mean_cost": float(rm.mean()),
                "rmc_diff_vs_baseline": rd, "rmc_diff_ci_low": rlo, "rmc_diff_ci_high": rhi,
                "p_perm_rmc": paired_permutation_test(rm, base_rm, seed=seed) if m != baseline else float("nan"),
            }
        )
    out = pd.DataFrame(rows)
    mask = out["method"] != baseline
    for col in ("p_mcnemar", "p_perm_rmc"):
        out.loc[mask, col + "_holm"] = holm_adjust(out.loc[mask, col].to_numpy())
    return out


def paired_rate_comparison_sweep(classified: pd.DataFrame, surface: str, seed: int = 0) -> pd.DataFrame:
    """Paired replacement for ``pairwise_rate_diff_ci`` + the Welch test on
    ``run_sweep`` output: every optimizer pair compared on the shared
    initializations (aligned by ``run_id``), exact McNemar on "reached a
    local min", paired-bootstrap CI on the rate difference, Holm-adjusted
    over all pairs. Requires that optimizers share ``x0`` per ``run_id``."""
    sub = classified[classified["surface"] == surface]
    wide = sub.pivot(index="run_id", columns="optimizer", values="classification")
    if wide.isna().any().any():
        raise ValueError("optimizers do not share the same set of runs; cannot pair")
    x0 = {o: np.stack(sub[sub["optimizer"] == o].sort_values("run_id")["x0"].to_numpy()) for o in wide.columns}
    ref = next(iter(x0.values()))
    for o, v in x0.items():
        if v.shape != ref.shape or not np.array_equal(v, ref):
            raise ValueError(f"optimizer {o!r} does not share initializations; pairing is invalid")
    rows = []
    for a, b in combinations(sorted(wide.columns), 2):
        ia = (wide[a] == CLASS_MIN).to_numpy()
        ib = (wide[b] == CLASS_MIN).to_numpy()
        d, lo, hi = paired_bootstrap_diff(ia, ib, seed=seed)
        mc = mcnemar_exact(ia, ib)
        rows.append({"surface": surface, "optimizer_a": a, "optimizer_b": b, "rate_diff": d,
                     "ci_low": lo, "ci_high": hi, "a_only": mc["a_only"], "b_only": mc["b_only"],
                     "p_mcnemar": mc["p_value"]})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm_adjust(out["p_mcnemar"].to_numpy())
        out["significant_holm05"] = out["p_holm"] < 0.05
    return out
