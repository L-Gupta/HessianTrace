# HessianTrace

HessianTrace compares optimizers on synthetic nonconvex objectives. The
original sweep classifies stationary points using dense Hessians and a
Newton-step gate. The saddle-escape benchmark measures the cost of reaching
an approximate second-order stationary point (SOSP) from shared starts.

## Setup

Use Python 3.12. On macOS and Linux, activate with `source .venv/bin/activate`.
On Windows PowerShell, use `.venv\Scripts\Activate.ps1`.

```sh
python -m venv .venv
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q
```

Run the original sweep with
`python scripts/run_experiment.py --n-inits 100 --max-steps 3000`.
It writes classifications, paired local-minimum rate comparisons and
trajectories to `results/`. The original walkthrough is in
[notebooks/report.ipynb](notebooks/report.ipynb).

## Saddle-escape benchmark

On four exact- and near-saddle conditions for the ill-conditioned quartic,
negative-curvature steps reached 500/500 approximate SOSPs within 5,000
gradient-equivalents. Perturbed gradient descent reached 136–311/500 in
those conditions. On random starts, the success-rate comparison against
perturbed gradient descent did not reach significance after global Holm
adjustment in any condition.

See the [research report](docs/escape-benchmark.md) for the protocol,
paired results, limitations, artifact descriptions and reproduction commands.
