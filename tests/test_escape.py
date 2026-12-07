"""Escape algorithms: analytic saddles/minima, cost accounting, determinism."""

import numpy as np
import pytest

from hessiantrace.curvature import Oracle
from hessiantrace.escape import EscapeConfig, evaluate_runs, run_escape
from hessiantrace.surfaces import ill_conditioned_saddle, saddle_quartic

S = saddle_quartic(6)           # origin: saddle (3 negative directions); minima at +-1 per saddle coord
O = Oracle(S)


def _run(cfg, x0, seed=0):
    return evaluate_runs(O, run_escape(S, x0, cfg, seed=seed, oracle=O), cfg.eps_g, cfg.eps_h)


def test_gd_false_stops_at_exact_saddle():
    r = _run(EscapeConfig("gd", eta=0.05, max_cost=500), np.zeros((3, 6)))
    assert r["declared"].all() and not r["sosp"].any() and r["false_stop"].all()
    assert (r["lam_min_final"] < -1.9).all()  # analytic lambda_min = -2


def test_curvature_escape_reaches_analytic_minimum_from_exact_saddle():
    cfg = EscapeConfig("curv", eta=0.05, max_cost=3000)
    runs = run_escape(S, np.zeros((5, 6)), cfg, seed=1, oracle=O)
    r = evaluate_runs(O, runs, cfg.eps_g, cfg.eps_h)
    assert r["success"].all()
    x = np.stack(r["x_final"])
    np.testing.assert_allclose(np.abs(x[:, 3:]), 1.0, atol=1e-3)   # saddle coords at +-1
    np.testing.assert_allclose(x[:, :3], 0.0, atol=1e-3)           # bowl coords at 0
    assert r["strict_min"].all()


def test_pgd_escapes_with_enough_patience():
    cfg = EscapeConfig("pgd", eta=0.05, pgd_radius=1e-2, pgd_t_thres=200, max_cost=5000)
    r = _run(cfg, np.zeros((5, 6)))
    assert r["success"].all()


def test_pgd_false_stops_if_t_thres_too_short_for_weak_curvature():
    s = ill_conditioned_saddle(6, gamma=0.1, seed=0)
    o = Oracle(s)
    cfg = EscapeConfig("pgd", eta=0.01, pgd_radius=1e-4, pgd_t_thres=10, max_cost=3000)
    r = evaluate_runs(o, run_escape(s, np.zeros((4, 6)), cfg, seed=0, oracle=o), cfg.eps_g, cfg.eps_h)
    assert r["false_stop"].all()   # a documented PGD failure mode, not a bug


def test_detect_mode_flags_saddle_without_moving():
    cfg = EscapeConfig("curv", escape_mode="detect", eta=0.05)
    runs = run_escape(S, np.zeros((2, 6)), cfg, oracle=O)
    assert (runs["status"] == "saddle_detected").all() and (runs["n_escapes"] == 0).all()
    assert not runs["declared"].any()


def test_cost_accounting_identity_and_counts():
    cfg = EscapeConfig("curv", eta=0.05, max_cost=3000)
    runs = run_escape(S, np.zeros((3, 6)), cfg, seed=0, oracle=O)
    expect = runs["n_grad"] + cfg.hvp_cost * runs["n_hvp"] + cfg.obj_cost * runs["n_obj"]
    np.testing.assert_allclose(runs["cost"], expect)
    assert (runs["n_hvp"] > 0).all() and (runs["n_lanczos"] >= 2).all()  # checked at saddle AND at the end
    gd = run_escape(S, np.ones((3, 6)) * 0.3, EscapeConfig("gd"), oracle=O)
    assert (gd["n_hvp"] == 0).all()


def test_budget_is_respected_and_reported():
    cfg = EscapeConfig("gd", eta=1e-5, max_cost=50)
    runs = run_escape(S, np.ones((2, 6)) * 0.5, cfg, oracle=O)
    assert (runs["status"] == "budget").all() and (runs["cost"] <= 51).all()
    assert not runs["declared"].any()


def test_reproducible_given_seed():
    cfg = EscapeConfig("pgd", eta=0.05, pgd_t_thres=100)
    a = run_escape(S, np.zeros((4, 6)), cfg, seed=5, oracle=O)
    b = run_escape(S, np.zeros((4, 6)), cfg, seed=5, oracle=O)
    np.testing.assert_array_equal(np.stack(a["x_final"]), np.stack(b["x_final"]))
    c = run_escape(S, np.zeros((4, 6)), cfg, seed=6, oracle=O)
    assert not np.array_equal(np.stack(a["x_final"]), np.stack(c["x_final"]))


def test_divergent_step_size_is_reported_nonfinite_not_crash():
    cfg = EscapeConfig("gd", eta=50.0, max_cost=2000)
    runs = run_escape(S, np.ones((3, 6)), cfg, oracle=O)
    r = evaluate_runs(O, runs, cfg.eps_g, cfg.eps_h)
    assert (runs["status"] == "nonfinite").all()
    assert not r["success"].any()


def test_rows_are_independent_of_batch_composition():
    cfg = EscapeConfig("curv", eta=0.05, max_cost=2000)
    x0 = np.vstack([np.zeros((1, 6)), np.full((3, 6), 0.4)])
    solo = run_escape(S, x0[:1], cfg, seed=0, oracle=O)
    both = run_escape(S, x0, cfg, seed=0, oracle=O)
    assert solo.loc[0, "n_grad"] == both.loc[0, "n_grad"]
    assert solo.loc[0, "status"] == both.loc[0, "status"]


def test_invalid_config_raises():
    with pytest.raises(ValueError):
        run_escape(S, np.zeros((1, 6)), EscapeConfig("newton"), oracle=O)
    with pytest.raises(ValueError):
        run_escape(S, np.zeros((1, 6)), EscapeConfig("curv", escape_mode="x"), oracle=O)


def test_keras_budget_row_reports_gradient_count():
    from hessiantrace.escape import run_keras_as_escape

    runs = run_keras_as_escape(
        S, "saddle_quartic", "SGD", np.full((1, 6), 0.4),
        lr=1e-5, max_steps=3, eps_g=1e-3,
    )
    assert runs.loc[0, "status"] == "budget"
    assert runs.loc[0, "n_grad"] == runs.loc[0, "cost"] == 3
