"""Dense vs matrix-free (Lanczos/HVP) extreme-eigenvalue estimation.

Surface: Rosenbrock-d (tridiagonal Hessian, O(d) memory to evaluate), so the
only O(d^2) object is the dense Hessian that the baseline builds. Each
dimension runs in a fresh subprocess so peak RSS is attributable.

Usage: python scripts/run_scaling_benchmark.py [--dims 50 200 1000 2000] [--tol 1e-3]
"""
from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "results" / "scaling"


def worker(d: int, tol: float, dense: bool) -> dict:
    import numpy as np
    from hessiantrace.curvature import Oracle, lanczos_min_eig
    from hessiantrace.surfaces import rosenbrock

    rng = np.random.default_rng(0)
    surf = rosenbrock(dim=d)
    oracle = Oracle(surf)
    x = rng.uniform(-1, 1, d)
    oracle.hvp(x[None], x[None])  # warm-up/tracing
    rss_to_mb = 1e-6 if sys.platform == "darwin" else 1024 / 1e6
    res = {"d": d, "tol": tol, "dense_hessian_MB": 8 * d * d / 1e6}
    t = time.perf_counter()
    if not dense:
        lz = lanczos_min_eig(oracle, x, rng, tol=tol, maxiter=5000)
        res.update(lanczos_s=time.perf_counter() - t, lanczos_hvp=lz.n_hvp, lanczos_lam=lz.lam,
               lanczos_resid=lz.residual, lanczos_converged=lz.converged)
        res["lanczos_only_peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_to_mb
    if dense:
        t = time.perf_counter()
        h = oracle.dense_hessian(x[None])[0]
        lam = float(np.linalg.eigvalsh(h)[0])
        res.update(dense_s=time.perf_counter() - t, dense_lam=lam,
                   dense_peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_to_mb)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[50, 200, 1000, 2000])
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--worker", type=int)
    ap.add_argument("--dense", type=int, default=1)
    a = ap.parse_args()
    if a.worker:
        print(json.dumps(worker(a.worker, a.tol, bool(a.dense)))); return
    import pandas as pd

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in a.dims:
        # separate processes: lanczos-only vs dense so RSS is not contaminated
        lz = json.loads(subprocess.check_output([sys.executable, __file__, "--worker", str(d), "--tol", str(a.tol), "--dense", "0"], text=True).strip().splitlines()[-1])
        dn = json.loads(subprocess.check_output([sys.executable, __file__, "--worker", str(d), "--tol", str(a.tol), "--dense", "1"], text=True).strip().splitlines()[-1])
        row = {**lz, **dn, "abs_err": abs(lz["lanczos_lam"] - dn["dense_lam"])}
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / "scaling.csv", index=False)
        print(row, flush=True)


if __name__ == "__main__":
    main()
