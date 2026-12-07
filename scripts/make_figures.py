"""Figures from results/escape_benchmark/{curves,summary}.csv (and scaling)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "results"
SHOW = ["gd", "pgd", "curv-negcurv", "curv-perturb", "Adam", "SGD+Momentum"]
COL = {"gd": "#7f7f7f", "pgd": "#1f77b4", "curv-negcurv": "#d62728", "curv-perturb": "#ff7f0e",
       "Adam": "#2ca02c", "SGD+Momentum": "#9467bd"}


def main():
    b = ROOT / "escape_benchmark"
    (b / "figures").mkdir(exist_ok=True)
    curves = pd.read_csv(b / "curves.csv")
    for kind in ["near", "exact", "random"]:
        sub = curves[curves.kind == kind]
        surfs = list(sub.surface.unique())
        if not surfs:
            continue
        fig, axes = plt.subplots(1, len(surfs), figsize=(3.1 * len(surfs), 3), sharey=True, squeeze=False)
        for ax, s in zip(axes[0], surfs):
            for m in SHOW:
                c = sub[(sub.surface == s) & (sub.method == m)]
                if len(c):
                    ax.plot(c.budget, c.p, color=COL[m], label=m, lw=1.6)
                    ax.fill_between(c.budget, c.lo, c.hi, color=COL[m], alpha=0.15, lw=0)
            ax.set_title(s, fontsize=9); ax.set_xlabel("budget (grad-equivalents)")
        axes[0][0].set_ylabel("P(certified SOSP within budget)")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, fontsize=8, loc="lower center", ncol=len(SHOW))
        fig.suptitle(f"Convergence probability vs. budget — inits: {kind}", fontsize=10)
        fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.savefig(b / "figures" / f"success_vs_budget_{kind}.png", dpi=130); plt.close(fig)
    sc = ROOT / "scaling" / "scaling.csv"
    if sc.exists():
        d = pd.read_csv(sc)
        fig, ax = plt.subplots(1, 2, figsize=(7, 3))
        ax[0].loglog(d.d, d.dense_s, "o-", label="dense (d HVPs + eigh)"); ax[0].loglog(d.d, d.lanczos_s, "s-", label="Lanczos (HVP only)")
        ax[0].set_xlabel("dimension d"); ax[0].set_ylabel("seconds"); ax[0].legend(fontsize=7)
        ax[1].loglog(d.d, d.dense_hessian_MB, "o-", label="dense Hessian size"); ax[1].loglog(d.d, d.dense_peak_rss_MB, "^--", label="peak RSS (dense)")
        ax[1].loglog(d.d, d.lanczos_only_peak_rss_MB, "s-", label="peak RSS (Lanczos)")
        ax[1].set_xlabel("dimension d"); ax[1].set_ylabel("MB"); ax[1].legend(fontsize=7)
        for panel in ax:
            panel.set_xticks(d.d, [str(dim) for dim in d.d])
            panel.tick_params(axis="x", which="minor", labelbottom=False)
        fig.tight_layout(); fig.savefig(ROOT / "scaling" / "scaling.png", dpi=130)


if __name__ == "__main__":
    main()
