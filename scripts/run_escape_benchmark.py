"""Paired, budget-aware saddle-escape benchmark.

Protocol (all of it is recorded in results/escape_benchmark/config.json):
  1. TUNING on disjoint seeds (TUNE_SEEDS): per (surface, method) pick the
     step size (and PGD radius / t_thres) with the best success@budget on a
     mixed random+near-saddle tuning set. Evaluation seeds never touch this.
  2. EVALUATION on EVAL_SEEDS: every method sees the *identical* set of
     initializations (units keyed by (seed, run_id)).
  3. Success = the method DECLARED termination and a dense-Hessian check at
     the returned point certifies an (eps_g, eps_h)-SOSP. Failures are kept.
  4. Paired analysis (McNemar, paired bootstrap, sign-flip permutation,
     Holm) vs PGD and vs GD, plus success-probability-vs-budget curves.

Usage: python scripts/run_escape_benchmark.py [--quick] [--out DIR]
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from hessiantrace import stats
from hessiantrace.curvature import Oracle
from hessiantrace.escape import EscapeConfig, evaluate_runs, run_escape, run_keras_as_escape
from hessiantrace.surfaces import ill_conditioned_saddle, rastrigin, saddle_quartic

EPS_G, EPS_H, BUDGET = 1e-3, 1e-2, 5000.0
EVAL_SEEDS = list(range(10))
TUNE_SEEDS = [1000, 1001, 1002]
N_PER_SEED, N_PER_SEED_TUNE = 50, 30
KERAS = ["SGD", "SGD+Momentum", "Adam", "RMSprop"]
ETA_GRID = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
PGD_GRID = list(itertools.product([1e-3, 1e-2, 1e-1], [50, 200, 1000]))  # radius, t_thres


def build_surfaces():
    return {
        "saddle_quartic_d2": (saddle_quartic(2), ["random", "near", "exact"]),
        "saddle_quartic_d10": (saddle_quartic(10), ["random", "near", "exact"]),
        "saddle_quartic_d50": (saddle_quartic(50), ["random", "near", "exact"]),
        "ill_cond_d10": (ill_conditioned_saddle(10, gamma=0.1), ["random", "near", "exact"]),
        "ill_cond_d50": (ill_conditioned_saddle(50, gamma=0.1), ["random", "near", "exact"]),
        "rastrigin_d2": (rastrigin(2), ["random"]),
        "rastrigin_d10": (rastrigin(10), ["random"]),
    }


def make_inits(surface, kind: str, seeds, n_per: int, near_radius: float = 1e-3):
    """Rows ordered by (seed, run_id). `exact`: the origin (a strict saddle
    of the saddle surfaces; algorithm randomness is the only variation)."""
    xs, sd, rid = [], [], []
    for s in seeds:
        rng = np.random.default_rng(10_000 + s)
        if kind == "random":
            x = surface.sample_inits(n_per, seed=10_000 + s)
        elif kind == "near":
            x = rng.uniform(-near_radius, near_radius, (n_per, surface.dim))
        elif kind == "exact":
            x = np.zeros((n_per, surface.dim))
        else:
            raise ValueError(kind)
        xs.append(x); sd += [s] * n_per; rid += list(range(n_per))
    return np.vstack(xs), np.array(sd), np.array(rid)


def run_method(surface, key, oracle, x0, name, params, seed):
    if name in KERAS:
        return run_keras_as_escape(surface, key, name, x0, lr=params["eta"], max_steps=int(BUDGET), eps_g=EPS_G)
    cfg = EscapeConfig(eps_g=EPS_G, eps_h=EPS_H, max_cost=BUDGET, **params)
    return run_escape(surface, x0, cfg, seed=seed, oracle=oracle)


def best_from_tuning(df: pd.DataFrame) -> dict:
    """(surface, method) -> params with the highest tuning success, ties
    broken by lower mean cost. Pure function of the tuning table, so a
    finished tuning phase is reusable without recomputation."""
    best = {}
    for (key, name), g in df.groupby(["surface", "method"]):
        row = g.sort_values(["tune_success", "tune_mean_cost"], ascending=[False, True], kind="stable").iloc[0]
        best[(key, name)] = json.loads(row["params"])
    return best


def write_checkpoint(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(f".{path.name}")
    frame.to_csv(temporary, index=False, compression="gzip" if path.suffix == ".gz" else None)
    temporary.replace(path)


def tune(surfaces, quick, ckpt: Path, log):
    frames = []
    for key, (surface, kinds) in surfaces.items():
        f = ckpt / f"tune_{key}.csv"
        if f.exists():
            frames.append(pd.read_csv(f)); log(f"[tune] {key}: loaded checkpoint"); continue
        t0 = time.time()
        rows = []
        oracle = Oracle(surface)
        parts = [make_inits(surface, k, TUNE_SEEDS, N_PER_SEED_TUNE) for k in kinds if k != "exact"]
        x0 = np.vstack([p[0] for p in parts])
        grids = {
            "gd": [{"method": "gd", "eta": e} for e in ETA_GRID],
            "pgd": [{"method": "pgd", "eta": e, "pgd_radius": r, "pgd_t_thres": t}
                    for e in ETA_GRID for r, t in PGD_GRID],
            "curv-negcurv": [{"method": "curv", "escape_mode": "negcurv", "eta": e} for e in ETA_GRID],
        }
        for k in KERAS:
            grids[k] = [{"eta": e} for e in ETA_GRID]
        if quick:
            grids = {k: v[::3] for k, v in grids.items()}
        for name, grid in grids.items():
            for params in grid:
                r = evaluate_runs(oracle, run_method(surface, key, oracle, x0, name, params, 7), EPS_G, EPS_H)
                rows.append({"surface": key, "method": name, "params": json.dumps(params),
                             "tune_success": (r["success_cost"] <= BUDGET).mean(), "tune_mean_cost": r["cost"].mean(),
                             "tune_nonfinite": (r["status"] == "nonfinite").mean()})
        df = pd.DataFrame(rows)
        write_checkpoint(df, f)
        frames.append(df)
        log(f"[tune] {key}: {len(rows)} configs in {time.time() - t0:.0f}s")
    tuning = pd.concat(frames, ignore_index=True)
    return best_from_tuning(tuning), tuning


def variants(best, key):
    """Methods evaluated on a surface: tuned baselines + ablations. The
    curv variants reuse the tuned curv-negcurv step size so that ablations
    change exactly one thing."""
    cur = best[(key, "curv-negcurv")]
    v = {name: best[(key, name)] for name in ["gd", "pgd", *KERAS]}
    v["curv-negcurv"] = cur
    v["curv-perturb"] = {**cur, "escape_mode": "perturb", "pgd_radius": best[(key, "pgd")]["pgd_radius"]}
    v["curv-detect"] = {**cur, "escape_mode": "detect"}
    v["curv-negcurv|tol1e-1"] = {**cur, "lanczos_tol": 1e-1}
    v["curv-negcurv|tol1e-6"] = {**cur, "lanczos_tol": 1e-6}
    v["curv-negcurv|alpha0.01"] = {**cur, "nc_alpha0": 0.01}
    v["curv-negcurv|alpha1"] = {**cur, "nc_alpha0": 1.0}
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny smoke run")
    ap.add_argument("--fresh", action="store_true", help="ignore existing checkpoints")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results" / "escape_benchmark"))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ckpt = out / ("checkpoints-quick" if args.quick else "checkpoints"); ckpt.mkdir(exist_ok=True)
    if args.fresh:
        for f in ckpt.glob("*"):
            if f.name.startswith(("tune_", "eval_", ".tune_", ".eval_")) and f.is_file():
                f.unlink()
    t_start = time.time()

    def log(msg):
        print(f"{msg}  [t+{time.time() - t_start:.0f}s]", flush=True)

    global EVAL_SEEDS, N_PER_SEED
    if args.quick:
        EVAL_SEEDS, N_PER_SEED = [0, 1], 10

    surfaces = build_surfaces()
    if args.quick:
        surfaces = {k: surfaces[k] for k in ["saddle_quartic_d10", "ill_cond_d10"]}
    best, tuning = tune(surfaces, args.quick, ckpt, log)
    tuning.to_csv(out / "tuning.csv", index=False)
    # Evaluation is deliberately a function of the tuned parameters only.
    todo = [(k, kind) for k, (_, kinds) in surfaces.items() for kind in kinds]
    all_runs, done_cfg = [], 0
    for key, (surface, kinds) in surfaces.items():
        oracle = Oracle(surface)
        for kind in kinds:
            f = ckpt / f"eval_{key}_{kind}.csv.gz"
            tc = time.time()
            if f.exists():
                all_runs.append(pd.read_csv(f)); note = "checkpoint"
            else:
                x0, seeds, rids = make_inits(surface, kind, EVAL_SEEDS, N_PER_SEED)
                parts = []
                for name, params in variants(best, key).items():
                    r = evaluate_runs(oracle, run_method(surface, key, oracle, x0, name, params, 123), EPS_G, EPS_H)
                    r["method"] = name
                    r["surface"], r["kind"], r["seed"], r["run_id"] = key, kind, seeds, rids
                    parts.append(r.drop(columns=["x0", "x_final", "x_check1"]))
                df = pd.concat(parts, ignore_index=True)
                write_checkpoint(df, f); all_runs.append(df); note = f"{time.time() - tc:.0f}s"
            done_cfg += 1
            nf = all_runs[-1]
            log(f"[eval] {key}/{kind} ({done_cfg}/{len(todo)}, {note}); "
                f"diverged rows this config: {(nf['status'] == 'nonfinite').sum()}")
    runs = pd.concat(all_runs, ignore_index=True)
    runs.to_csv(out / "runs.csv.gz", index=False)

    budgets = np.linspace(0, BUDGET, 101)
    summ, paired, curves = [], [], []
    for (key, kind), g in runs.groupby(["surface", "kind"]):
        for m, gm in g.groupby("method"):
            k, n = int((gm["success_cost"] <= BUDGET).sum()), len(gm)
            p, lo, hi = stats.wilson_ci(k, n)
            conv = gm.dropna(subset=["lam_err_check1"])
            summ.append({
                "surface": key, "kind": kind, "method": m, "n": n, "success": p, "ci_low": lo, "ci_high": hi,
                "false_stop": gm["false_stop"].mean(),
                "budget_exhausted": (gm["status"] == "budget").mean(),
                "nonfinite": (gm["status"] == "nonfinite").mean(),
                "nc_step_failed": (gm["status"] == "nc_step_failed").mean(),
                "restricted_mean_cost": stats.restricted_mean_cost(gm["success_cost"].to_numpy(), BUDGET).mean(),
                "mean_n_grad": gm["n_grad"].mean(), "mean_n_hvp": gm["n_hvp"].mean(), "mean_n_obj": gm["n_obj"].mean(),
                "mean_wall_lanczos_s": gm["wall_lanczos_s"].mean(),
                "lanczos_unconverged_frac": (gm["n_lanczos_unconverged"] > 0).mean() if gm["n_lanczos"].sum() else np.nan,
                "lam_abs_err_median": conv["lam_err_check1"].abs().median() if len(conv) else np.nan,
                "lam_abs_err_max": conv["lam_err_check1"].abs().max() if len(conv) else np.nan,
            })
            c, clo, chi = stats.success_curve_band(gm.sort_values(["seed", "run_id"])["success_cost"].to_numpy(), budgets, n_boot=500)
            curves.append(pd.DataFrame({"surface": key, "kind": kind, "method": m, "budget": budgets, "p": c, "lo": clo, "hi": chi}))
        for base in ["pgd", "gd"]:
            pc = stats.paired_method_comparison(g, base, BUDGET, n_boot=4000)
            pc.insert(0, "baseline", base); pc.insert(0, "kind", kind); pc.insert(0, "surface", key)
            paired.append(pc)
    summary = pd.DataFrame(summ)
    paired = pd.concat(paired, ignore_index=True)
    for col in ("p_mcnemar", "p_perm_rmc"):  # global Holm over the whole family, per baseline
        for base, idx in paired[paired["method"] != paired["baseline"]].groupby("baseline").groups.items():
            paired.loc[idx, col + "_holm_global"] = stats.holm_adjust(paired.loc[idx, col].to_numpy())
    summary.to_csv(out / "summary.csv", index=False)
    paired.to_csv(out / "paired.csv", index=False)
    pd.concat(curves).to_csv(out / "curves.csv", index=False)
    with open(out / "config.json", "w") as f:
        json.dump({"eps_g": EPS_G, "eps_h": EPS_H, "budget": BUDGET, "eval_seeds": EVAL_SEEDS, "tune_seeds": TUNE_SEEDS,
                   "n_per_seed": N_PER_SEED, "n_per_seed_tune": N_PER_SEED_TUNE, "eta_grid": ETA_GRID,
                   "pgd_grid_radius_tthres": PGD_GRID, "cost_model": {"hvp": 2.0, "obj": 1 / 3},
                   "tuned_params": {f"{k[0]}|{k[1]}": v for k, v in best.items()}, "quick": args.quick,
                   "keras_step": "compiled tf.function (see optimizers.run_sweep)"}, f, indent=2)
    print(f"done in {time.time() - t_start:.0f}s -> {out}")


if __name__ == "__main__":
    main()
