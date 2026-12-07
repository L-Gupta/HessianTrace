"""Matrix-free curvature: Hessian-vector products and extreme-eigenvalue
estimation with explicit uncertainty reporting.

* ``Oracle.hvp`` implements Pearlmutter's (1994) R-operator trick in
  forward-over-reverse form: one forward-mode tangent pushed through the
  reverse-mode gradient. Cost is a small constant multiple of one gradient
  and memory is O(d); no d x d matrix is ever formed.
* ``lanczos_min_eig`` wraps ARPACK's implicit-restart Lanczos
  (``scipy.sparse.linalg.eigsh``) around the HVP and returns not just an
  estimate but a residual, a convergence flag and the HVP count.

What the estimate does and does not certify
-------------------------------------------
For a unit vector v, the Rayleigh quotient v^T H v >= lambda_min(H) always.
So a *negative* Ritz value is a rigorous certificate of negative curvature
(and v is a usable escape direction). The converse is NOT rigorous: a
Ritz value >= -tau means "Lanczos found no direction worse than -tau",
and the start vector could be
(nearly) orthogonal to the bottom eigenvector. ``residual`` = ||Hv - theta v||
bounds the distance from theta to *some* eigenvalue, not to the smallest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import tensorflow as tf
from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, LinearOperator, eigsh

from .surfaces import Surface


class Oracle:
    """Batched gradient / objective / HVP for a Surface. Rows are
    independent, so differentiating the sum of per-row losses yields the
    stack of per-row gradients (and per-row HVPs for per-row tangents).
    """

    def __init__(self, surface: Surface):
        self.surface = surface
        d = surface.dim
        spec = tf.TensorSpec([None, d], tf.float64)

        @tf.function(input_signature=[spec])
        def _loss(x):
            return surface.loss_fn(x)

        @tf.function(input_signature=[spec])
        def _grad(x):
            with tf.GradientTape() as t:
                t.watch(x)
                total = tf.reduce_sum(surface.loss_fn(x))
            return t.gradient(total, x)

        @tf.function(input_signature=[spec, spec])
        def _hvp(x, v):
            with tf.autodiff.ForwardAccumulator(x, v) as acc:
                with tf.GradientTape() as t:
                    t.watch(x)
                    total = tf.reduce_sum(surface.loss_fn(x))
                g = t.gradient(total, x)
            return acc.jvp(g)

        self._loss, self._grad, self._hvp = _loss, _grad, _hvp

    def loss(self, x: np.ndarray) -> np.ndarray:
        return self._loss(tf.constant(np.atleast_2d(x), tf.float64)).numpy()

    def grad(self, x: np.ndarray) -> np.ndarray:
        return self._grad(tf.constant(np.atleast_2d(x), tf.float64)).numpy()

    def hvp(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        return self._hvp(
            tf.constant(np.atleast_2d(x), tf.float64), tf.constant(np.atleast_2d(v), tf.float64)
        ).numpy()

    def dense_hessian(self, x: np.ndarray) -> np.ndarray:
        """Dense Hessians for a batch ``x`` of shape (n, d) via d batched
        HVPs against basis vectors. Returns (n, d, d). O(n d^2) memory --
        used as ground truth only, never inside the optimizers."""
        x = np.atleast_2d(x)
        n, d = x.shape
        cols = np.empty((n, d, d))
        for j in range(d):
            e = np.zeros((n, d))
            e[:, j] = 1.0
            cols[:, :, j] = self.hvp(x, e)
        return (cols + cols.transpose(0, 2, 1)) / 2.0


def _plain_lanczos(matvec, d: int, v0: np.ndarray, m: int) -> tuple[float, np.ndarray]:
    """m-step Lanczos with full reorthogonalization; returns the smallest
    Ritz pair. Used only when ARPACK returns nothing (no converged pair),
    so callers still get a valid Rayleigh-quotient upper bound on lambda_min."""
    m = max(1, min(m, d))
    q = np.zeros((m, d))
    alpha, beta = np.zeros(m), np.zeros(m)
    q[0] = v0 / np.linalg.norm(v0)
    k = m
    for j in range(m):
        w = matvec(q[j])
        alpha[j] = q[j] @ w
        w = w - q[: j + 1].T @ (q[: j + 1] @ w)
        w = w - q[: j + 1].T @ (q[: j + 1] @ w)  # twice is enough
        b = np.linalg.norm(w)
        if j + 1 == m:
            break
        if b < 1e-12:
            k = j + 1
            break
        beta[j] = b
        q[j + 1] = w / b
    t = np.diag(alpha[:k]) + np.diag(beta[: k - 1], 1) + np.diag(beta[: k - 1], -1)
    w_t, v_t = np.linalg.eigh(t)
    vec = q[:k].T @ v_t[:, 0]
    return float(w_t[0]), vec / np.linalg.norm(vec)


@dataclass
class LanczosResult:
    lam: float          # Ritz estimate of lambda_min (an upper bound on it)
    vec: np.ndarray     # unit Ritz vector
    residual: float     # ||H v - lam v||
    converged: bool     # ARPACK reached its tolerance within maxiter
    n_hvp: int          # HVPs consumed (includes the residual check)
    exact: bool = False  # dense fallback for tiny d


def lanczos_min_eig(
    oracle: Oracle,
    x: np.ndarray,
    rng: np.random.Generator,
    tol: float = 1e-3,
    maxiter: int = 200,
    ncv: int | None = None,
    dense_below: int = 6,
) -> LanczosResult:
    """Smallest algebraic Hessian eigenpair at ``x`` using HVPs only.

    Never raises on non-convergence: it returns the best Ritz pair with
    ``converged=False`` so callers can expose the uncertainty. Non-finite
    curvature yields ``lam=nan``.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    d = x.size
    count = 0
    if not np.all(np.isfinite(x)):
        return LanczosResult(float("nan"), np.zeros(d), float("nan"), False, 0)

    if d == 1 or d < dense_below:  # ARPACK needs k < n and is wasteful here
        h = oracle.dense_hessian(x[None, :])[0]
        count = d
        if not np.all(np.isfinite(h)):
            return LanczosResult(float("nan"), np.zeros(d), float("nan"), False, count, True)
        w, v = np.linalg.eigh(h)
        return LanczosResult(float(w[0]), v[:, 0], 0.0, True, count, True)

    x2 = x[None, :]

    def matvec(v):
        nonlocal count
        count += 1
        return oracle.hvp(x2, np.asarray(v, dtype=np.float64).reshape(1, d))[0]

    op = LinearOperator((d, d), matvec=matvec, dtype=np.float64)
    v0 = rng.standard_normal(d)
    converged = True
    try:
        w, v = eigsh(op, k=1, which="SA", tol=tol, maxiter=maxiter, v0=v0, ncv=ncv)
    except ArpackNoConvergence as e:
        converged = False
        if len(e.eigenvalues):
            w, v = e.eigenvalues, e.eigenvectors
        else:  # nothing converged: fall back to a short plain Lanczos run
            lam0, vec0 = _plain_lanczos(matvec, d, v0, m=min(d, 20))
            w, v = np.array([lam0]), vec0[:, None]
    except (ArpackError, ValueError, FloatingPointError):
        lam0, vec0 = _plain_lanczos(matvec, d, v0, m=min(d, 20))
        w, v = np.array([lam0]), vec0[:, None]
        converged = False

    lam = float(w[0])
    vec = v[:, 0] / np.linalg.norm(v[:, 0])
    if not (np.isfinite(lam) and np.all(np.isfinite(vec))):
        return LanczosResult(float("nan"), np.zeros(d), float("nan"), False, count)
    hv = matvec(vec)  # one more HVP for an honest residual
    resid = float(np.linalg.norm(hv - lam * vec))
    if not (np.isfinite(lam) and np.isfinite(resid)):
        return LanczosResult(float("nan"), vec, float("nan"), False, count)
    return LanczosResult(lam, vec, resid, converged, count)
