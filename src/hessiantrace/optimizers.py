"""Optimizer sweep: run many independent random initializations against a
loss surface simultaneously (batched as rows of one TF variable) and log
per-run convergence outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd
import tensorflow as tf

from .surfaces import Surface

# Reasonable default learning rates per optimizer family. Rosenbrock's
# curvature (~O(b)=100) is far steeper than the other two surfaces, so it
# gets its own smaller rates to avoid immediate divergence; gradients are
# also clipped by norm as a second safety net so every optimizer is at
# least numerically comparable rather than blowing up to NaN. Clipping is
# done per row in run_sweep, not via Keras's clipnorm: clipnorm takes the
# norm of the whole (n_inits, dim) gradient tensor, which would let one
# steep run shrink every other run's step and couple runs that are meant
# to be independent.
DEFAULT_LR = {
    "rosenbrock": {"SGD": 1e-3, "SGD+Momentum": 1e-3, "Adam": 5e-2, "RMSprop": 2e-2},
    "saddle_quartic": {"SGD": 2e-2, "SGD+Momentum": 1e-2, "Adam": 5e-2, "RMSprop": 5e-2},
    "rastrigin": {"SGD": 1e-2, "SGD+Momentum": 5e-3, "Adam": 3e-2, "RMSprop": 3e-2},
}

CLIP_NORM = 5.0


def _lr_schedule(lr: float, max_steps: int) -> tf.keras.optimizers.schedules.LearningRateSchedule:
    """Exponential decay applied identically across optimizers. Without
    decay, adaptive methods (Adam/RMSprop) take a fixed-size step forever
    and can hover indefinitely near a minimum without ever crossing a
    strict gradient-norm threshold -- decay lets every optimizer actually
    settle, so "steps to converge" measures real convergence speed rather
    than an artifact of a constant step size.
    """
    return tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=lr,
        decay_steps=max(1, max_steps // 4),
        decay_rate=0.5,
        staircase=False,
    )


def make_optimizer(name: str, lr: float, max_steps: int) -> tf.keras.optimizers.Optimizer:
    schedule = _lr_schedule(lr, max_steps)
    if name == "SGD":
        return tf.keras.optimizers.SGD(learning_rate=schedule)
    if name == "SGD+Momentum":
        return tf.keras.optimizers.SGD(learning_rate=schedule, momentum=0.9)
    if name == "Adam":
        return tf.keras.optimizers.Adam(learning_rate=schedule)
    if name == "RMSprop":
        return tf.keras.optimizers.RMSprop(learning_rate=schedule)
    raise ValueError(f"unknown optimizer {name!r}")


OPTIMIZER_NAMES = ["SGD", "SGD+Momentum", "Adam", "RMSprop"]


@dataclass
class SweepResult:
    runs: pd.DataFrame              # one row per initialization
    trajectories: dict[int, np.ndarray]  # run_id -> (steps_logged, dim) positions, subset only


def run_sweep(
    surface: Surface,
    surface_key: str,
    optimizer_name: str,
    n_inits: int = 100,
    max_steps: int = 3000,
    grad_tol: float = 1e-3,
    lr: Optional[float] = None,
    seed: int = 0,
    n_trajectories_kept: int = 8,
    trajectory_stride: int = 5,
    x0: Optional[np.ndarray] = None,
    freeze_on_converge: bool = True,
) -> SweepResult:
    """Run one optimizer from ``n_inits`` starting points.

    ``x0`` overrides the random sampler so that several optimizers can be
    run from *identical* initializations (needed for paired comparisons).

    ``freeze_on_converge``: once a row's gradient norm drops below
    ``grad_tol`` the row is frozen at the iterate where that was measured
    (``x_conv``). The legacy behaviour (False) keeps updating converged
    rows, so ``x_final`` drifts away from the point that satisfied the
    convergence test (momentum/Adam can even leave the basin), and the
    stationary-point classification described a different point than the
    convergence event. In both modes ``x_conv`` / ``grad_norm_conv`` are
    the iterate at the first-order event and the gradient norm *evaluated
    at that iterate*; ``grad_norm_final`` is, as before, the gradient at
    the last evaluated iterate (one update behind ``x_final``).
    """
    if lr is None:
        lr = DEFAULT_LR[surface_key][optimizer_name]

    if x0 is None:
        x0 = surface.sample_inits(n_inits, seed=seed)
    else:
        x0 = np.asarray(x0, dtype=np.float64)
        n_inits = len(x0)
    x = tf.Variable(x0, dtype=tf.float64)
    optimizer = make_optimizer(optimizer_name, lr, max_steps)

    n_keep = min(n_trajectories_kept, n_inits)
    traj_logs = {i: [x0[i].copy()] for i in range(n_keep)}

    # The whole update -- gradient, per-row clipping, optimizer step,
    # convergence bookkeeping, freezing and divergence handling -- is ONE
    # compiled tf.function, so the Python loop only issues a call (and reads
    # a single "all rows done" scalar every ``check_every`` steps). The
    # previous eager loop did ~6 tensor->NumPy copies per step and ran
    # diverged rows to the full budget; per-step semantics are unchanged.
    optimizer.build([x])
    step_i = tf.Variable(0, dtype=tf.int64)
    conv = tf.Variable(np.zeros(n_inits, dtype=bool))
    dead = tf.Variable(np.zeros(n_inits, dtype=bool))      # diverged (non-finite) rows
    steps_v = tf.Variable(np.full(n_inits, -1, dtype=np.int64))
    dead_step_v = tf.Variable(np.full(n_inits, -1, dtype=np.int64))
    xc_v = tf.Variable(x0.copy())
    gnc_v = tf.Variable(np.full(n_inits, np.nan))
    gn_last = tf.Variable(np.full(n_inits, np.nan))

    @tf.function
    def train_step():
        step_i.assign_add(1)
        with tf.GradientTape() as tape:
            total = tf.reduce_sum(surface.loss_fn(x))
        grad = tape.gradient(total, x)
        x_prev = tf.identity(x)  # the point at which `grad` was evaluated
        optimizer.apply_gradients([(tf.clip_by_norm(grad, CLIP_NORM, axes=[-1]), x)])
        gn = tf.norm(grad, axis=-1)
        done_before = conv | dead
        new_conv = tf.logical_not(done_before) & (gn < grad_tol)
        finite = tf.reduce_all(tf.math.is_finite(x), axis=-1)
        new_dead = tf.logical_not(done_before) & tf.logical_not(new_conv) & tf.logical_not(finite)
        dead_step_v.assign(tf.where(new_dead, step_i, dead_step_v))
        steps_v.assign(tf.where(new_conv, step_i, steps_v))
        xc_v.assign(tf.where(new_conv[:, None], x_prev, xc_v))
        gnc_v.assign(tf.where(new_conv, gn, gnc_v))
        conv.assign(conv | new_conv)
        dead.assign(dead | new_dead)
        gn_last.assign(gn)
        # frozen rows sit exactly at the iterate that met the test; diverged
        # rows are parked at their last finite iterate
        freeze_mask = (conv if freeze_on_converge else tf.zeros_like(conv)) | dead
        target = tf.where(conv[:, None], xc_v, x_prev) if freeze_on_converge else x_prev
        x.assign(tf.where(freeze_mask[:, None], target, x))
        return tf.reduce_all(conv | dead)

    # Early exit is only an optimization when frozen rows cannot change; in
    # legacy (non-freezing) mode x_final depends on the exact stop step.
    check_every = 25 if freeze_on_converge else 1
    for step in range(1, max_steps + 1):
        all_done = train_step()
        if n_keep and step % trajectory_stride == 0:
            x_np = x.numpy()
            for i in range(n_keep):
                traj_logs[i].append(x_np[i].copy())
        if step % check_every == 0 and bool(all_done.numpy()):
            break

    converged_mask = conv.numpy()
    dead_mask = dead.numpy()
    steps_to_converge = steps_v.numpy()
    gradient_evaluations = np.where(converged_mask, steps_to_converge,
                                    np.where(dead_mask, dead_step_v.numpy(), max_steps))
    x_conv = xc_v.numpy()
    gn_conv = gnc_v.numpy()
    grad_norm = gn_last.numpy()
    x_final = x.numpy()
    x_conv[~converged_mask] = x_final[~converged_mask]
    final_loss = surface.loss_np(x_final)
    final_grad_norm = grad_norm  # from last iteration

    rows = []
    for i in range(n_inits):
        rows.append(
            {
                "surface": surface_key,
                "optimizer": optimizer_name,
                "run_id": i,
                "seed": seed,
                "lr": lr,
                "x0": x0[i],
                "x_final": x_final[i],
                "x_conv": x_conv[i],
                "grad_norm_conv": float(gn_conv[i]),
                "nonfinite": bool(dead_mask[i]),
                "n_grad": int(gradient_evaluations[i]),
                "loss_final": float(final_loss[i]),
                "grad_norm_final": float(final_grad_norm[i]),
                "converged": bool(converged_mask[i]),
                "steps_to_converge": int(steps_to_converge[i]) if converged_mask[i] else max_steps,
            }
        )
    runs = pd.DataFrame(rows)
    trajectories = {i: np.stack(v) for i, v in traj_logs.items()}
    return SweepResult(runs=runs, trajectories=trajectories)


def run_full_grid(
    surfaces: dict[str, Surface],
    optimizer_names: list[str] = OPTIMIZER_NAMES,
    n_inits: int = 100,
    max_steps: int = 3000,
    grad_tol: float = 1e-3,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict[tuple[str, str], dict[int, np.ndarray]]]:
    """Run every (surface, optimizer) pair and return a single concatenated
    runs DataFrame plus a dict of trajectories keyed by (surface, optimizer).
    """
    all_runs = []
    all_traj = {}
    for surface_key, surface in surfaces.items():
        for opt_name in optimizer_names:
            result = run_sweep(
                surface,
                surface_key,
                opt_name,
                n_inits=n_inits,
                max_steps=max_steps,
                grad_tol=grad_tol,
                seed=seed,
            )
            all_runs.append(result.runs)
            all_traj[(surface_key, opt_name)] = result.trajectories
    return pd.concat(all_runs, ignore_index=True), all_traj
