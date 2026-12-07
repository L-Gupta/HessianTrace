# Saddle-escape evaluation

## Protocol

The benchmark covers saddle-quartic in dimensions 2, 10 and 50,
ill-conditioned quartic in dimensions 10 and 50, and Rastrigin in
dimensions 2 and 10. The quartics use random starts, starts uniform in
`[-0.001, 0.001]` per coordinate and starts exactly at the origin.
Rastrigin uses random starts. Each of the 17 conditions has 500 paired
units (10 seeds × 50 starts), evaluated on 13 methods or configurations.
All methods share the same ordered starting points within a condition.
The exact-start results describe repeated trials from one point.

Learning rates and perturbed gradient descent (PGD) settings were tuned on
disjoint seeds, using random and near starts where available. The tuning
grid and winning settings are in [config.json](../results/escape_benchmark/config.json).
The curvature ablations reuse the selected learning rate and vary the
escape action, eigensolver tolerance or initial backtracking step.

The curvature-gated method runs gradient descent until the gradient norm
is at most 0.001. It then estimates the smallest Hessian eigenpair via
implicit-restart Lanczos using TensorFlow forward-over-reverse
Hessian-vector products (HVPs). In small dimensions it uses a dense
fallback. When the estimated curvature is below −0.01, it backtracks along
the signed Ritz direction until finding objective decrease. The PGD
baseline uses a small-gradient trigger, a uniform ball perturbation and
an objective-decrease check after a fixed wait. Both are experimental
implementations. The contribution is the paired evaluation of established
ideas from Pearlmutter (1994), Jin et al. (2017), Agarwal et al. (2017)
and Carmon et al. (2018).

An evaluation succeeds within budget if the method declares termination,
the returned point has gradient norm ≤ 0.001 and dense Hessian minimum
eigenvalue ≥ −0.01, and the recorded cost is ≤ 5,000. Cost is
`n_grad + 2*n_hvp + n_obj/3`. Evaluation calls are excluded. A terminal
check can cross the cutoff. The archived run-level success flag records
declaration plus the dense test before budget filtering. The summary,
paired statistics and curves apply the cutoff to the recorded success cost.
Restricted mean cost caps each run at 5,000, including all failures.

The report uses Wilson intervals on individual rates and a paired
percentile bootstrap on differences. McNemar's exact test uses discordant
success pairs. A Monte Carlo sign-flip test compares restricted mean costs
under within-pair exchangeability. Global Holm adjustment covers the
comparisons within each baseline and endpoint across all conditions.
Curve bands are pointwise bootstrap intervals.

## Results

| Ill-conditioned quartic | Negative curvature | PGD | Paired gain (95% bootstrap CI) | Restricted mean cost difference |
|---|---:|---:|---:|---:|
| 10D exact | 500/500 | 311/500 | +37.8 pp [33.6, 42.2] | −1,672 |
| 10D near | 500/500 | 303/500 | +39.4 pp [35.6, 44.2] | −1,662 |
| 50D exact | 500/500 | 163/500 | +67.4 pp [63.2, 71.4] | −1,765 |
| 50D near | 500/500 | 136/500 | +72.8 pp [68.8, 76.6] | −1,709 |

The four success-rate comparisons have global Holm-adjusted McNemar
p-values below 0.001. GD succeeded on zero trials in these four conditions.
On random starts, the largest gain over PGD was 2.4 percentage points
(50D ill-conditioned quartic, adjusted p = 0.0625). Both methods reached
100% on all saddle-quartic conditions and both random-start Rastrigin
conditions. On the 50D exact saddle-quartic, the negative-curvature method
used 16.48 more gradient-equivalents on average than PGD.

Across first curvature checks for the default negative-curvature
configuration, the maximum absolute error against the dense eigenvalue
was 4.64 × 10⁻⁹. This is an empirical error on these surfaces. A Ritz
direction with sufficiently negative Rayleigh quotient witnesses negative
curvature, while the absence of such a direction is heuristic evidence.
The residual bounds the distance to an eigenvalue, which may differ from
the smallest one.

[Exact-start curves](../results/escape_benchmark/figures/success_vs_budget_exact.png) ·
[Near-start curves](../results/escape_benchmark/figures/success_vs_budget_near.png) ·
[Random-start curves](../results/escape_benchmark/figures/success_vs_budget_random.png)

## Reproduction and scope

```sh
# Small protocol run in a separate directory
python scripts/run_escape_benchmark.py --quick --out results/quick
# Full protocol in a separate directory to preserve the archive
python scripts/run_escape_benchmark.py --out results/reproduction
# Render figures from the archived CSVs
python scripts/make_figures.py
# Bounded scaling check (macOS/Linux)
python scripts/run_scaling_benchmark.py --dims 50 200 500
```

The full archived run took about 58 minutes. The runner saves tuning
checkpoints per surface and evaluation checkpoints per condition. Reuse
the same output directory to resume the same configuration. Use a new
directory after changing the protocol or implementation.

The [archive](../results/escape_benchmark/) contains 525 tuning rows and
110,500 run rows, plus the configuration, summary, paired comparisons,
and curves. It preserves the original completed evaluation from the
handover, which predates the compiled Keras runner and checkpoint
support. The summary's success rates and Wilson intervals were aligned
with the existing paired comparisons and curves using the archived costs.
Fresh tuning applies the same cutoff and uses the current runner, so
exact numerical replay is unverified. The [legacy sweep CSV](../results/baseline/main_01aec1f_classified_runs_nox.csv)
records the original 2D sweep at commit `01aec1f` with 100 starts per
optimizer and surface, 3,000 maximum steps and seed 0. It is separate from
the paired saddle-escape experiment.

The experiments use synthetic objectives and the stated oracle-cost
weights. The results measure approximate stationarity, with no guarantee
of a local or global minimum. Unit-level inference conditions on this
initialization and batching protocol, without modeling seed-level
clustering. Curvature memory depends on both the objective's HVP and the
Lanczos basis size. The rotated quartic itself stores a dense rotation.
The scaling check uses one Rosenbrock point per dimension and measures
process-wide peak RSS, including library overhead.

On the macOS arm64 check (Python 3.12.16, TensorFlow 2.19.1, NumPy 2.1.3,
SciPy 1.18.1), Lanczos used 32, 42 and 52 HVPs at dimensions 50, 200
and 500, compared with 50, 200 and 500 HVPs for dense assembly.
The largest absolute eigenvalue difference was 5.23 × 10⁻⁵.
[Scaling data](../results/scaling/scaling.csv) · [Scaling figure](../results/scaling/scaling.png)
