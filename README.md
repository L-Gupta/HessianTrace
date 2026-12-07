# HessianTrace

**Where does an optimizer actually stop, and what does it cost to get off a saddle?**

When a training run stops improving, a tiny gradient does not say what
happened. The point may be a minimum, a maximum or a saddle, and a saddle
looks like convergence to any method that only checks the gradient. The
Hessian can tell them apart: the signs of its eigenvalues name the kind of
stationary point.

HessianTrace is a TensorFlow research codebase with two parts. The first
sweeps four optimizers over synthetic non-convex surfaces and classifies
every stopping point from its Hessian. The second is a paired, budgeted
benchmark of saddle-escape methods that asks when spending Hessian-vector
products on negative-curvature steps beats a cheaper random perturbation.

## Key findings

- **Gradient norm alone mislabels stalls.** The classification sweep
  separates runs that reached a verified local minimum from runs that merely
  stopped moving. On Rosenbrock, SGD had 0/100 runs classified as a local
  minimum within 3,000 steps, while Adam and SGD+Momentum had 100/100 and
  RMSprop 96/100.
- **Negative curvature escaped sticky saddles that PGD often did not.** In four
  exact- and near-saddle conditions, negative-curvature steps reached
  500/500 approximate second-order stationary points (SOSPs) within 5,000 gradient-equivalents. Perturbed
  gradient descent (PGD) reached 136–311/500 in the same conditions, and
  plain gradient descent reached none.
- **The advantage is specific to sticky saddles.** On random starts, the
  largest gain over PGD was 2.4 percentage points (50D ill-conditioned
  quartic, Holm-adjusted p = 0.0625), and no random-start comparison reached
  significance after global Holm adjustment. Both methods reached 100% on
  every saddle-quartic condition and on both random-start Rastrigin
  conditions.
- **The curvature estimate is cheap and accurate on these surfaces.**
  Matrix-free Lanczos used 32, 42 and 52 Hessian-vector products at
  dimensions 50, 200 and 500, against 50, 200 and 500 for dense assembly. The
  largest absolute eigenvalue difference was 5.23 × 10⁻⁵.

All results use synthetic objectives. They measure approximate stationarity,
not progress on a learning problem. The scope is spelled out in
[docs/escape-benchmark.md](docs/escape-benchmark.md).

## What it does

| Part | What it does | Where |
|---|---|---|
| **Surfaces** | Differentiable TensorFlow loss surfaces whose gradients and Hessians come from autodiff, not hand-derived formulas | [surfaces.py](src/hessiantrace/surfaces.py) |
| **Optimizer sweep** | Runs many independent starts as rows of one TensorFlow variable, with per-row gradient clipping so runs stay independent | [optimizers.py](src/hessiantrace/optimizers.py) |
| **Classification** | Computes the dense Hessian at each stopping point, gates on Newton-step length, and labels minimum, maximum, saddle or not converged | [hessian.py](src/hessiantrace/hessian.py) |
| **Matrix-free curvature** | Hessian-vector products by forward-over-reverse autodiff, plus implicit-restart Lanczos for the smallest eigenpair | [curvature.py](src/hessiantrace/curvature.py) |
| **Saddle escape** | Plain GD, perturbed GD and a curvature-gated method that share one loop, stopping rule and cost model | [escape.py](src/hessiantrace/escape.py) |
| **Statistics** | Bootstrap and Wilson intervals, Welch's t-test, exact McNemar, sign-flip permutation tests, Holm adjustment | [stats.py](src/hessiantrace/stats.py) |

### Surfaces

| Surface | Structure | Used in |
|---|---|---|
| Rosenbrock | Narrow curved valley (a = 1, b = 100); global minimum at all ones | Sweep |
| Saddle quartic | Generalized x² − y² with a quartic term so it is bounded below; a genuine saddle at the origin and 2·n_saddle local minima at ±1 | Sweep and escape benchmark (2, 10, 50 dimensions) |
| Rastrigin | Quadratic bowl with cosine ripples, many regularly spaced local minima | Sweep and escape benchmark (2, 10 dimensions) |
| Ill-conditioned quartic | Rotated quadratic with one weak negative eigenvalue (−0.1), condition number 100 on the rest, plus a quartic; a sticky strict saddle at the origin | Escape benchmark (10, 50 dimensions) |

## How classification works

1. Run an optimizer until the gradient norm falls below 10⁻³ or the step
   budget ends.
2. Compute the dense Hessian at the stopping point by batched
   Hessian-vector products against the basis vectors.
3. Compute the Newton-step length with eigenvalues floored for stability. If
   it exceeds 0.05, the run is labeled `not_converged`: eigenvalue signs are
   only meaningful at a stationary point.
4. Otherwise label the point by the signs of the eigenvalues (tolerance
   10⁻⁴): local minimum, local maximum or saddle.

Matrix-free curvature is used inside the escape methods; the dense Hessian
is used as ground truth only, never inside an optimizer.

## The classification sweep

The archived sweep ([results/baseline](results/baseline/)) is the original
2D run at commit `01aec1f`: four optimizers (SGD, SGD+Momentum, Adam,
RMSprop) on three surfaces, 100 starts each, 3,000 maximum steps, seed 0.
It comes to 1,200 runs. Starting points are shared across optimizers, so
rate comparisons are paired.

| Surface | SGD | SGD+Momentum | Adam | RMSprop |
|---|---|---|---|---|
| Rosenbrock | 0 local min, 100 not converged | 100 local min | 100 local min | 96 local min, 4 not converged |
| Saddle quartic | 100 local min | 100 local min | 100 local min | 100 local min |
| Rastrigin | 100 local min | 100 local min | 100 local min | 100 local min |

Counts are of 100 runs. On the saddle quartic, random starts never stalled
at the saddle, which is why the second experiment forces the issue with
exact and near-saddle starts.

Convergence rates carry percentile-bootstrap intervals. Steps to converge
are compared by Welch's t-test, and paired rate differences use shared
starts with Holm adjustment across pairs.

## The saddle-escape benchmark

Three methods share one loop, one first-order stopping rule
(‖g‖ ≤ 0.001) and one cost model, so their budgets are comparable:

| Method | What it does |
|---|---|
| `gd` | Plain gradient descent. Stops at the first first-order stationary point, which may be a saddle |
| `pgd` | Perturbed gradient descent (Jin et al., 2017): on a small gradient, add a uniform perturbation from a ball, run more steps, and stop only if the objective failed to decrease |
| `curv` | Curvature-gated escape: cheap gradient steps until the gradient is small, then a Lanczos estimate of the smallest Hessian eigenpair. If it is below −0.01, take a backtracked step along the Ritz vector; otherwise stop and declare an approximate SOSP |

The `curv` method also has ablations: random perturbation gated by the
Lanczos check, detection only, and variants over the eigensolver tolerance
and the initial backtracking step. Cost is counted in gradient-equivalents:
`n_grad + 2·n_hvp + n_obj/3`.

The protocol covers 17 conditions, each with 500 paired units
(10 seeds × 50 starts) and 13 methods or configurations. Learning rates and
PGD settings were tuned on disjoint seeds. Success means the method declares
termination, the point has gradient norm ≤ 0.001 and dense minimum
eigenvalue ≥ −0.01, and the recorded cost is within 5,000.

### Results

| Ill-conditioned quartic | Negative curvature | PGD | Paired gain (95% bootstrap CI) |
|---|---:|---:|---:|
| 10D exact start | 500/500 | 311/500 | +37.8 pp [33.6, 42.2] |
| 10D near start | 500/500 | 303/500 | +39.4 pp [35.6, 44.2] |
| 50D exact start | 500/500 | 163/500 | +67.4 pp [63.2, 71.4] |
| 50D near start | 500/500 | 136/500 | +72.8 pp [68.8, 76.6] |

The four success-rate comparisons have global Holm-adjusted McNemar
p-values below 0.001. Success-versus-budget curves show how quickly each
method pays off:

![Success versus budget, exact starts](results/escape_benchmark/figures/success_vs_budget_exact.png)

[Near-start curves](results/escape_benchmark/figures/success_vs_budget_near.png) ·
[Random-start curves](results/escape_benchmark/figures/success_vs_budget_random.png)

Negative curvature is not free. On the 50D exact saddle quartic it used 16.48
more gradient-equivalents on average than PGD, and on random starts it
provided no significant advantage.

### Scaling

![Lanczos versus dense Hessian scaling](results/scaling/scaling.png)

Measured on one Rosenbrock point per dimension on macOS arm64 (Python 3.12,
TensorFlow 2.19.1), reporting process-wide peak resident memory including
library overhead. See [results/scaling](results/scaling/scaling.csv).

## Quick start

Use Python 3.12. On macOS and Linux, activate with `source .venv/bin/activate`.
On Windows PowerShell, use `.venv\Scripts\Activate.ps1`.

```sh
python -m venv .venv
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q
```

Run the original sweep. It writes classifications, paired local-minimum rate
comparisons and trajectories to `results/`:

```sh
python scripts/run_experiment.py --n-inits 100 --max-steps 3000
```

Run the saddle-escape benchmark:

```sh
# Small protocol run in a separate directory
python scripts/run_escape_benchmark.py --quick --out results/quick
# Full protocol in a separate directory, preserving the archive
python scripts/run_escape_benchmark.py --out results/reproduction
# Render figures from the archived CSVs
python scripts/make_figures.py
# Bounded scaling check (macOS/Linux)
python scripts/run_scaling_benchmark.py --dims 50 200 500
```

The full archived run took about 58 minutes. The runner checkpoints tuning
per surface and evaluation per condition; reuse the same output directory to
resume, and use a new one after changing the protocol or implementation. The
original walkthrough is in [notebooks/report.ipynb](notebooks/report.ipynb).

## Testing

`python -m pytest -q` runs 7 test modules covering curvature estimation,
escape methods, Hessian and surface correctness, classification, paired
statistics, and sweep consistency and independence (that runs sharing a
batch do not influence each other).

## Statistics

| Question | Method |
|---|---|
| Individual success rates | Wilson score interval (well behaved at 0 and 1) |
| Paired success-rate difference | Paired percentile bootstrap resampling units jointly, plus exact McNemar on discordant pairs |
| Cost difference | Restricted mean cost (failures charged the full budget) with a Monte Carlo sign-flip test |
| Many comparisons | Holm adjustment across all conditions, per baseline and endpoint |
| Curve bands | Pointwise bootstrap over units |

## Limits

- **Synthetic objectives only.** No neural network training is involved.
- **Approximate stationarity.** The success criterion certifies a point that
  is first- and approximately second-order stationary, not a local or global
  minimum.
- **A heuristic negative result.** A Ritz vector with a sufficiently negative
  Rayleigh quotient is a rigorous witness of negative curvature. The
  converse is not: failing to find one is evidence, not proof, because the
  Lanczos start vector can be nearly orthogonal to the bottom eigenvector.
- **Experimental implementations.** The contribution is a paired,
  budget-aware evaluation of established ideas (Pearlmutter 1994; Jin et al.
  2017; Agarwal et al. 2017; Carmon et al. 2018), not a new algorithm.
- **Seed-level clustering is not modelled.** Unit-level inference conditions
  on this initialization and batching protocol.
- **Replay is not exact.** The archive predates the compiled Keras runner and
  checkpoint support, so exact numerical replay of fresh tuning is
  unverified. See [docs/escape-benchmark.md](docs/escape-benchmark.md).

## Repository layout

```
src/hessiantrace/    surfaces, optimizers, hessian, curvature, escape, stats, pipeline, viz
scripts/             run_experiment, run_escape_benchmark, run_scaling_benchmark, make_figures
tests/               unit and consistency tests
results/baseline/    original 2D sweep (commit 01aec1f)
results/escape_benchmark/   525 tuning rows, 110,500 run rows, summary, paired comparisons, figures
results/scaling/     Lanczos versus dense scaling data and figure
docs/                escape-benchmark research report
notebooks/           original walkthrough
```

## References

- Pearlmutter, *Fast exact multiplication by the Hessian*, 1994.
- Agarwal, Allen-Zhu, Bullins, Hazan and Ma, *Finding approximate local minima faster than gradient descent*, 2017.
- Jin, Ge, Netrapalli, Kakade and Jordan, *How to escape saddle points efficiently*, 2017.
- Carmon, Duchi, Hinder and Sidford, *Accelerated methods for non-convex optimization*, 2018.
