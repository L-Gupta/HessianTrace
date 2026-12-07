"""Regression: the convergence event, the recorded position and the
stationary-point classification must all refer to the same iterate."""

import numpy as np
import pytest

from hessiantrace.curvature import Oracle
from hessiantrace.hessian import (
    classify_dataframe, classify_point, newton_step_length, sosp_certificate,
)
from hessiantrace.optimizers import run_sweep
from hessiantrace.surfaces import saddle_quartic


@pytest.mark.parametrize("opt", ["SGD+Momentum", "Adam"])
def test_converged_rows_are_frozen_at_the_event_iterate(opt):
    s = saddle_quartic(2)
    x0 = s.sample_inits(40, seed=3)
    new = run_sweep(s, "saddle_quartic", opt, max_steps=1500, grad_tol=1e-3, x0=x0).runs
    conv = new[new["converged"]]
    assert len(conv) > 0
    xc = np.stack(conv["x_conv"].to_numpy())
    np.testing.assert_array_equal(xc, np.stack(conv["x_final"].to_numpy()))   # no drift after the event
    g = Oracle(s).grad(xc)
    np.testing.assert_allclose(np.linalg.norm(g, axis=1), conv["grad_norm_conv"].to_numpy(), rtol=1e-9)
    assert (conv["grad_norm_conv"] < 1e-3).all()


def test_legacy_mode_drifts_away_from_convergence_event():
    s = saddle_quartic(2)
    x0 = s.sample_inits(40, seed=3)
    old = run_sweep(s, "saddle_quartic", "SGD+Momentum", max_steps=1500, x0=x0, freeze_on_converge=False).runs
    conv = old[old["converged"]]
    drift = np.linalg.norm(np.stack(conv["x_final"].to_numpy()) - np.stack(conv["x_conv"].to_numpy()), axis=1)
    assert (drift > 0).any()   # documents the original defect; fixed path above shows 0
    # even legacy x_conv is a point whose gradient is below tol
    assert (conv["grad_norm_conv"] < 1e-3).all()


def test_shared_initializations_make_runs_paired():
    s = saddle_quartic(2)
    x0 = s.sample_inits(10, seed=1)
    a = run_sweep(s, "saddle_quartic", "SGD", max_steps=50, x0=x0).runs
    b = run_sweep(s, "saddle_quartic", "Adam", max_steps=50, x0=x0).runs
    np.testing.assert_array_equal(np.stack(a["x0"].to_numpy()), np.stack(b["x0"].to_numpy()))


def test_classify_dataframe_uses_convergence_iterate():
    s = saddle_quartic(2)
    runs = run_sweep(s, "saddle_quartic", "Adam", n_inits=20, max_steps=800, seed=2).runs
    out = classify_dataframe({"saddle_quartic": s}, runs)
    conv = out[out["converged"]]
    assert (conv["newton_step"] < 0.05).all()


def test_nonfinite_hessian_is_reported_not_crashed():
    h = np.array([[np.nan, 0.0], [0.0, 1.0]])
    assert classify_point(h)["classification"] == "nonfinite"
    assert newton_step_length(np.array([1.0, 0.0]), h) == np.inf


def test_sosp_certificate_distinguishes_saddle_degenerate_and_strict_min():
    g0 = np.zeros(2)
    assert sosp_certificate(g0, np.diag([1.0, 2.0]))["strict_min"]
    sad = sosp_certificate(g0, np.diag([1.0, -0.5]))
    assert not sad["sosp"] and sad["fosp"]
    # flat direction (e.g. x^4 at 0, or a true saddle like x^3): an eps-SOSP, NOT a proven minimum
    flat = sosp_certificate(g0, np.diag([1.0, 0.0]))
    assert flat["sosp"] and not flat["strict_min"]
    # small but negative curvature within tolerance is still "approximately SOSP"
    assert sosp_certificate(g0, np.diag([1.0, -1e-3]), eps_h=1e-2)["sosp"]
    assert not sosp_certificate(np.array([1.0, 0.0]), np.eye(2))["sosp"]       # gradient too large
    assert not sosp_certificate(np.array([np.nan, 0.0]), np.eye(2))["finite"]


def test_summary_does_not_average_censored_steps_into_mean_steps():
    import pandas as pd
    from hessiantrace.stats import convergence_summary
    df = pd.DataFrame({
        "surface": "s", "optimizer": "o",
        "classification": ["local_min"] * 4,
        "converged": [True, True, False, False],
        "steps_to_converge": [10, 20, 3000, 3000],
    })
    row = convergence_summary(df, n_boot=50).iloc[0]
    assert row["mean_steps_to_min"] == 15.0          # censored 3000s excluded
    assert row["min_without_event_rate"] == 0.5     # and surfaced instead of hidden


def test_compiled_sgd_matches_independent_numpy_reference():
    """Compiled train step == plain NumPy SGD with the same decay/clip."""
    from hessiantrace.optimizers import CLIP_NORM
    s = saddle_quartic(2)           # f = x^2 + (-y^2 + y^4/2) -> grad = (2x, -2y + 2y^3)
    x0 = s.sample_inits(30, seed=9)
    T, lr = 60, 0.05
    out = run_sweep(s, "saddle_quartic", "SGD", max_steps=T, grad_tol=1e-300, lr=lr, x0=x0).runs
    x = x0.copy()
    for t in range(T):
        g = np.stack([2 * x[:, 0], -2 * x[:, 1] + 2 * x[:, 1] ** 3], axis=1)
        n = np.linalg.norm(g, axis=1, keepdims=True)
        g = g * np.minimum(1.0, CLIP_NORM / np.maximum(n, 1e-300))
        x = x - lr * 0.5 ** (t / max(1, T // 4)) * g
    np.testing.assert_allclose(np.stack(out["x_final"].to_numpy()), x, rtol=1e-6, atol=1e-9)


def test_nan_rows_are_flagged_parked_at_last_finite_iterate_and_exit_early():
    import tensorflow as tf
    from hessiantrace.surfaces import Surface
    # f = sum sqrt(x): at small x the clipped step jumps to x < 0 -> NaN gradient
    surf = Surface("sqrt", 2, (0.0, 1.0), lambda x: tf.reduce_sum(tf.sqrt(tf.cast(x, tf.float64)), axis=-1))
    x0 = np.array([[0.01, 0.01], [100.0, 100.0]])
    r = run_sweep(surf, "sqrt", "SGD", max_steps=10, lr=1.0, x0=x0).runs
    assert bool(r.loc[0, "nonfinite"]) and not bool(r.loc[1, "nonfinite"])
    assert np.isfinite(r.loc[0, "x_final"]).all()      # parked, not NaN
    # a diverged row must not block the all-rows-done early exit
    r2 = run_sweep(surf, "sqrt", "SGD", max_steps=100000, lr=1.0, grad_tol=10.0, x0=x0[:1]).runs
    assert bool(r2.loc[0, "nonfinite"]) or bool(r2.loc[0, "converged"])
