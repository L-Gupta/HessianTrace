"""Saddle-escape algorithms with explicit oracle-cost accounting.

Three methods share one loop, one first-order stopping rule
(``||g|| <= eps_g``) and one cost model, so their budgets are comparable:

``gd``      Plain gradient descent. Stops at the first first-order
            stationary point -- which may be a saddle ("false stop").
``pgd``     Perturbed gradient descent (Jin et al., ICML 2017, Alg. 1):
            on ``||g|| <= eps_g`` add a uniform perturbation from a ball of
            radius ``r``, run ``t_thres`` more steps, and stop only if the
            objective failed to decrease by ``f_thres``.
``curv``    Curvature-gated escape (this repo's hybrid): cheap GD steps
            until ``||g|| <= eps_g``; only then spend HVPs on a Lanczos
            estimate of lambda_min. If lambda_min < -eps_h, take a
            backtracked step along the (sign-corrected) Ritz vector
            (negative-curvature exploitation, cf. Carmon et al. 2018;
            Agarwal et al. 2017); otherwise stop and declare an approximate
            SOSP. ``escape_mode`` selects the ablations:
              ``negcurv``  step along the Ritz vector (default)
              ``perturb``  Lanczos-gated random perturbation (no eigenvector)
              ``detect``   report the saddle and stop (detection only)

The combination of "gate negative-curvature search on a small gradient"
and "Lanczos Ritz vector as the escape direction" is a standard recipe in
the literature; this module does not claim it as a new algorithm. The
contribution here is a controlled, paired, budget-aware measurement of
when it pays off.

Cost model (``cost`` column): ``n_grad + hvp_cost * n_hvp + obj_cost *
n_obj`` in gradient-equivalents. Defaults (hvp 2, objective 1/3) reflect
the usual 2-3x / ~1/3 reverse-mode ratios and are configurable; raw
counts and wall time are always reported alongside.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .curvature import Oracle, lanczos_min_eig
from .hessian import sosp_certificate
from .surfaces import Surface

METHODS = ("gd", "pgd", "curv")

# Terminal statuses
ST_ACTIVE = "active"
ST_FOSP = "first_order_stop"       # gd stopped at ||g|| <= eps_g
ST_PGD_STOP = "pgd_stop"           # PGD declared SOSP
ST_CURV_STOP = "curv_stop"         # Lanczos found no curvature below -eps_h
ST_DETECTED = "saddle_detected"    # detect-only mode
ST_BUDGET = "budget"
ST_NONFINITE = "nonfinite"
ST_NC_FAILED = "nc_step_failed"    # no decreasing step along the Ritz vector
DECLARED = {ST_FOSP, ST_PGD_STOP, ST_CURV_STOP}


@dataclass
class EscapeConfig:
    method: str = "gd"
    eta: float = 0.05               # gradient step size
    eps_g: float = 1e-3             # gradient tolerance
    eps_h: float = 1e-2             # curvature tolerance (SOSP: lam_min >= -eps_h)
    max_cost: float = 5000.0        # budget in gradient-equivalents
    hvp_cost: float = 2.0
    obj_cost: float = 1.0 / 3.0
    # PGD
    pgd_radius: float = 1e-2
    pgd_t_thres: int = 50
    pgd_f_thres: float = 1e-6       # required decrease over t_thres steps
    # curv
    escape_mode: str = "negcurv"
    lanczos_tol: float = 1e-3
    lanczos_maxiter: int = 200
    nc_alpha0: float = 0.1          # first trial step length along Ritz vector
    nc_max_halvings: int = 12
    label: str = ""

    def name(self) -> str:
        if self.label:
            return self.label
        return self.method if self.method != "curv" else f"curv-{self.escape_mode}"


def _unit_ball_noise(rng: np.random.Generator, n: int, d: int, radius: float) -> np.ndarray:
    z = rng.standard_normal((n, d))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return z * radius * rng.uniform(size=(n, 1)) ** (1.0 / d)


def run_escape(
    surface: Surface,
    x0: np.ndarray,
    cfg: EscapeConfig,
    seed: int = 0,
    oracle: Optional[Oracle] = None,
) -> pd.DataFrame:
    """Run ``cfg.method`` from every row of ``x0`` (independent runs) and
    return one row per run with the final iterate, termination status and
    exact oracle-call counts. Success is *not* decided here -- see
    ``evaluate_runs`` (dense, ground-truth Hessian)."""
    if cfg.method not in METHODS:
        raise ValueError(f"unknown method {cfg.method!r}")
    if cfg.escape_mode not in ("negcurv", "perturb", "detect"):
        raise ValueError(f"unknown escape_mode {cfg.escape_mode!r}")
    oracle = oracle or Oracle(surface)
    rng = np.random.default_rng(seed)
    x = np.array(x0, dtype=np.float64, copy=True)
    n, d = x.shape
    t0 = time.perf_counter()

    status = np.full(n, ST_ACTIVE, dtype=object)
    n_grad = np.zeros(n, dtype=np.int64)
    n_hvp = np.zeros(n, dtype=np.int64)
    n_obj = np.zeros(n, dtype=np.int64)
    n_escapes = np.zeros(n, dtype=np.int64)     # perturbations / NC steps taken
    n_lanczos = np.zeros(n, dtype=np.int64)
    n_lanczos_unconverged = np.zeros(n, dtype=np.int64)
    cost = np.zeros(n)
    # first curvature check bookkeeping (for eigenvalue-accuracy analysis)
    x_check1 = np.full((n, d), np.nan)
    lam_check1 = np.full(n, np.nan)
    resid_check1 = np.full(n, np.nan)
    conv_check1 = np.full(n, np.nan)
    hvp_check1 = np.zeros(n, dtype=np.int64)
    wall = np.zeros(n)
    # PGD state
    t_noise = np.full(n, -10**9, dtype=np.int64)
    f_tilde = np.zeros(n)
    x_tilde = x.copy()
    it = 0

    def total_cost(idx=slice(None)):
        return n_grad[idx] + cfg.hvp_cost * n_hvp[idx] + cfg.obj_cost * n_obj[idx]

    while True:
        active = status == ST_ACTIVE
        cost = total_cost()
        over = active & (cost >= cfg.max_cost)
        status[over] = ST_BUDGET
        active &= ~over
        if not active.any():
            break
        it += 1
        g = oracle.grad(x)
        n_grad[active] += 1
        gn = np.linalg.norm(g, axis=1)
        bad = active & ~np.isfinite(gn)
        status[bad] = ST_NONFINITE
        active &= ~bad
        small = active & (gn <= cfg.eps_g)

        if cfg.method == "gd":
            status[small] = ST_FOSP
        elif cfg.method == "pgd":
            # Jin et al. Alg. 1, with t counting steps taken since the start
            since = it - t_noise
            check = active & (since == cfg.pgd_t_thres)
            if check.any():
                f_now = oracle.loss(x).reshape(-1)
                n_obj[check] += 1
                stuck = check & (f_tilde - f_now < cfg.pgd_f_thres)
                status[stuck] = ST_PGD_STOP
                x[stuck] = x_tilde[stuck]
                active &= ~stuck
            perturb = active & small & (it - t_noise > cfg.pgd_t_thres)
            if perturb.any():
                idx = np.where(perturb)[0]
                x_tilde[idx] = x[idx]
                f_tilde[idx] = oracle.loss(x[idx]).reshape(-1)
                n_obj[idx] += 1
                n_escapes[idx] += 1
                t_noise[idx] = it
                x[idx] += _unit_ball_noise(rng, len(idx), d, cfg.pgd_radius)
                active &= ~perturb  # perturbation consumes this iteration
        else:  # curv
            for i in np.where(small)[0]:
                tl = time.perf_counter()
                res = lanczos_min_eig(
                    oracle, x[i], rng, tol=cfg.lanczos_tol, maxiter=cfg.lanczos_maxiter
                )
                n_hvp[i] += res.n_hvp
                n_lanczos[i] += 1
                if not res.converged:
                    n_lanczos_unconverged[i] += 1
                if n_lanczos[i] == 1:
                    x_check1[i] = x[i]
                    lam_check1[i], resid_check1[i] = res.lam, res.residual
                    conv_check1[i], hvp_check1[i] = float(res.converged), res.n_hvp
                if not np.isfinite(res.lam):
                    status[i] = ST_NONFINITE
                elif res.lam >= -cfg.eps_h:
                    status[i] = ST_CURV_STOP
                elif cfg.escape_mode == "detect":
                    status[i] = ST_DETECTED
                elif cfg.escape_mode == "perturb":
                    x[i] += _unit_ball_noise(rng, 1, d, cfg.pgd_radius)[0]
                    n_escapes[i] += 1
                else:  # negcurv: signed Ritz direction, backtracked on f
                    v = res.vec
                    s = -np.sign(v @ g[i])
                    if s == 0:
                        s = rng.choice([-1.0, 1.0])
                    f0 = oracle.loss(x[i])[0]
                    n_obj[i] += 1
                    alpha, moved = cfg.nc_alpha0, False
                    for _ in range(cfg.nc_max_halvings):
                        cand = x[i] + alpha * s * v
                        fc = oracle.loss(cand)[0]
                        n_obj[i] += 1
                        if np.isfinite(fc) and fc < f0 - 1e-12:
                            x[i], moved = cand, True
                            n_escapes[i] += 1
                            break
                        alpha *= 0.5
                    if not moved:
                        status[i] = ST_NC_FAILED
                wall[i] += time.perf_counter() - tl
                # the gradient step for this row is replaced by the escape move
            active &= ~small
            active &= status == ST_ACTIVE

        step_rows = active & (status == ST_ACTIVE)
        x[step_rows] -= cfg.eta * g[step_rows]
        nonfin = step_rows & ~np.all(np.isfinite(x), axis=1)
        status[nonfin] = ST_NONFINITE

    elapsed = time.perf_counter() - t0
    g_fin = oracle.grad(x)  # evaluation-only (not billed)
    cost = total_cost()
    df = pd.DataFrame(
        {
            "method": cfg.name(),
            "run_id": np.arange(n),
            "x0": list(np.asarray(x0)),
            "x_final": list(x),
            "grad_norm_final": np.linalg.norm(g_fin, axis=1),
            "status": status,
            "declared": [s in DECLARED for s in status],
            "n_grad": n_grad,
            "n_hvp": n_hvp,
            "n_obj": n_obj,
            "cost": cost,
            "n_escapes": n_escapes,
            "n_lanczos": n_lanczos,
            "n_lanczos_unconverged": n_lanczos_unconverged,
            "lam_check1": lam_check1,
            "resid_check1": resid_check1,
            "conv_check1": conv_check1,
            "hvp_check1": hvp_check1,
            "x_check1": list(x_check1),
            "wall_lanczos_s": wall,
            "wall_batch_s": elapsed,
        }
    )
    return df


def evaluate_runs(
    oracle: Oracle, runs: pd.DataFrame, eps_g: float, eps_h: float, loss_ref: Optional[float] = None
) -> pd.DataFrame:
    """Attach ground-truth (dense-Hessian) certificates at ``x_final`` and
    at the first-curvature-check point. Evaluation only; O(n d^2) memory.

    * ``sosp``: ``||g|| <= eps_g`` and ``lam_min >= -eps_h`` at x_final.
    * ``success``: algorithm *declared* termination AND ``sosp`` holds.
    * ``false_stop``: declared termination at a point that is not an SOSP.
    * ``success_cost``: cost at success, +inf otherwise (budget curves).
    """
    out = runs.copy()
    x = np.stack(out["x_final"].to_numpy())
    h = oracle.dense_hessian(x)
    g = oracle.grad(x)
    sosp, strict, lam, fin = [], [], [], []
    for i in range(len(out)):
        c = sosp_certificate(g[i], h[i], eps_g, eps_h)
        sosp.append(c["sosp"]); strict.append(c["strict_min"])
        lam.append(c["lam_min"]); fin.append(c["finite"])
    out["lam_min_final"] = lam
    out["sosp"] = sosp
    out["strict_min"] = strict
    out["finite"] = fin
    out["success"] = out["declared"] & out["sosp"]
    out["false_stop"] = out["declared"] & ~out["sosp"]
    out["success_cost"] = np.where(out["success"], out["cost"], np.inf)
    out["loss_final"] = oracle.loss(x).reshape(-1)

    xc = np.stack(out["x_check1"].to_numpy())
    have = np.isfinite(xc).all(axis=1)
    lam_true = np.full(len(out), np.nan)
    if have.any():
        hc = oracle.dense_hessian(xc[have])
        lam_true[have] = np.linalg.eigvalsh(hc)[:, 0]
    out["lam_true_check1"] = lam_true
    out["lam_err_check1"] = out["lam_check1"] - out["lam_true_check1"]
    return out


def run_keras_as_escape(
    surface: Surface, surface_key: str, optimizer_name: str, x0: np.ndarray, lr: float, max_steps: int, eps_g: float
) -> pd.DataFrame:
    """Run one of the existing Keras optimizers (``optimizers.run_sweep``)
    from ``x0`` and return rows in the ``run_escape`` schema: first-order
    stop at ``||g|| < eps_g``, cost = gradient evaluations, no HVPs. The
    row's ``x_final`` is the frozen iterate at the convergence event."""
    from .optimizers import run_sweep

    runs = run_sweep(
        surface, surface_key, optimizer_name, max_steps=max_steps, grad_tol=eps_g, lr=lr, x0=x0,
        n_trajectories_kept=0,
    ).runs
    n = len(runs)
    steps = runs["n_grad"].to_numpy()
    conv = runs["converged"].to_numpy()
    nan_x = [np.full(surface.dim, np.nan)] * n
    status = np.where(runs["nonfinite"], ST_NONFINITE, np.where(conv, ST_FOSP, ST_BUDGET))
    return pd.DataFrame(
        {
            "method": optimizer_name, "run_id": np.arange(n), "x0": list(np.asarray(x0)),
            "x_final": list(np.stack(runs["x_conv"].to_numpy())),
            "grad_norm_final": runs["grad_norm_conv"].fillna(runs["grad_norm_final"]).to_numpy(),
            "status": status, "declared": conv & ~runs["nonfinite"].to_numpy(),
            "n_grad": steps, "n_hvp": 0, "n_obj": 0, "cost": steps.astype(float),
            "n_escapes": 0, "n_lanczos": 0, "n_lanczos_unconverged": 0,
            "lam_check1": np.nan, "resid_check1": np.nan, "conv_check1": np.nan, "hvp_check1": 0,
            "x_check1": nan_x, "wall_lanczos_s": 0.0, "wall_batch_s": np.nan,
        }
    )
