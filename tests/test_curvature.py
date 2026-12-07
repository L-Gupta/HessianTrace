"""Matrix-free curvature vs. analytically known Hessians."""

import numpy as np
import pytest

from hessiantrace.curvature import Oracle, lanczos_min_eig
from hessiantrace.surfaces import ill_conditioned_saddle, rastrigin, rosenbrock, saddle_quartic


def test_hvp_matches_analytic_hessian_ill_conditioned_origin():
    s = ill_conditioned_saddle(7, gamma=0.2, seed=3)
    o = Oracle(s)
    rng = np.random.default_rng(0)
    v = rng.standard_normal((4, 7))
    # at the origin the quartic contributes nothing: H = A exactly
    hv = o.hvp(np.zeros((4, 7)), v)
    np.testing.assert_allclose(hv, v @ s.hessian_matrix.T, atol=1e-12)


def test_hvp_matches_analytic_hessian_saddle_quartic():
    # f = sum x_bowl^2 + sum(-y^2 + y^4/2): H = diag(2.., -2 + 6 y^2)
    s = saddle_quartic(4, n_saddle=2)
    o = Oracle(s)
    x = np.array([[0.3, -0.2, 0.5, -1.0]])
    h_diag = np.array([2.0, 2.0, -2 + 6 * 0.25, -2 + 6 * 1.0])
    v = np.array([[1.0, 2.0, 3.0, 4.0]])
    np.testing.assert_allclose(o.hvp(x, v)[0], h_diag * v[0], atol=1e-12)


@pytest.mark.parametrize("surf", [rosenbrock(5), rastrigin(5), ill_conditioned_saddle(5)])
def test_dense_hessian_is_symmetric_and_matches_hvp_columns(surf):
    o = Oracle(surf)
    x = np.random.default_rng(1).uniform(-0.8, 0.8, (2, surf.dim))
    h = o.dense_hessian(x)
    np.testing.assert_allclose(h, h.transpose(0, 2, 1), atol=1e-9)
    e = np.zeros((2, surf.dim)); e[:, 2] = 1.0
    np.testing.assert_allclose(h[:, :, 2], o.hvp(x, e), atol=1e-9)


def test_lanczos_recovers_known_negative_eigenvalue():
    s = ill_conditioned_saddle(40, kappa=100.0, gamma=0.1, seed=1)
    res = lanczos_min_eig(Oracle(s), np.zeros(40), np.random.default_rng(0), tol=1e-6)
    assert res.converged and not res.exact
    assert abs(res.lam - (-0.1)) < 1e-6
    assert res.residual < 1e-4
    u1 = np.linalg.eigh(s.hessian_matrix)[1][:, 0]
    assert abs(abs(res.vec @ u1) - 1.0) < 1e-6
    assert res.n_hvp < 40 * 40  # far fewer than d^2 work / never builds H


def test_lanczos_ritz_value_upper_bounds_lambda_min_even_when_unconverged():
    # Rayleigh quotient >= lambda_min always: a negative Ritz value is a
    # rigorous negative-curvature certificate, even at maxiter=2.
    s = ill_conditioned_saddle(30, kappa=1e3, gamma=0.05, seed=2)
    o = Oracle(s)
    res = lanczos_min_eig(o, np.zeros(30), np.random.default_rng(0), tol=1e-12, maxiter=2)
    assert res.lam >= -0.05 - 1e-9
    assert (not res.converged) or res.residual < 1e-3  # uncertainty is exposed, not hidden


def test_lanczos_small_dim_falls_back_to_exact():
    s = saddle_quartic(2)
    res = lanczos_min_eig(Oracle(s), np.zeros(2), np.random.default_rng(0))
    assert res.exact and res.converged
    assert res.lam == pytest.approx(-2.0)
    assert res.n_hvp == 2


def test_lanczos_nonfinite_point_returns_nan_not_exception():
    s = ill_conditioned_saddle(10)
    x = np.full(10, np.inf)
    res = lanczos_min_eig(Oracle(s), x, np.random.default_rng(0))
    assert np.isnan(res.lam) and not res.converged
