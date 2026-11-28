"""Distribution of the paired-bootstrap difference (method - random) of the paper's perplexity, from the per-document
losses -- the same resampling as significance.py (same rng seed, so the same CI and p-values).

Panels: one row per model; columns = the Average and each held-out set. Each panel: histogram of the B differences,
the observed difference, the 95% percentile interval and the zero line; the share of resamples at or above zero is the
one-sided p-value.

  PYTHONPATH=.scratch/pylib python -m src.train_gpt2_from_scratch.plot_bootstrap_delta --budget 50M --method rr4
  -> figures/bootstrap_delta_<method>_vs_random_<budget>.{pdf,png}
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from src.train_gpt2_from_scratch.significance import MODELS, NAMES, SETS, cells_arrays, load, metric


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", type=Path, default=Path("data/analysis/heldout_doc_losses.csv.gz"))
    parser.add_argument("--method", default="rr4")
    parser.add_argument("--baseline", default="random")
    parser.add_argument("--budget", default="50M")
    parser.add_argument("--seed", default="42")
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--rng-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None, help="Path without extension")
    args = parser.parse_args()
    a, b = args.baseline, args.method
    cols = ["Average"] + [label for _, label in SETS]

    fig, axes = plt.subplots(len(MODELS), len(cols), figsize=(3.0 * len(cols), 2.6 * len(MODELS)))
    for row, (model, mlabel) in enumerate(MODELS):
        cells = cells_arrays(load(args.table, model, args.budget, args.seed, [a, b]), a, b)
        rng = np.random.default_rng(args.rng_seed)
        obs_a = metric({k: v[0].sum() / v[2].sum() for k, v in cells.items()})
        obs_b = metric({k: v[1].sum() / v[2].sum() for k, v in cells.items()})
        rep_a, rep_b = {}, {}
        for k, (na, nb, t) in cells.items():
            idx = rng.integers(0, len(t), size=(args.replicates, len(t)))
            tt = t[idx].sum(1)
            rep_a[k], rep_b[k] = na[idx].sum(1) / tt, nb[idx].sum(1) / tt
        ra, rb = metric(rep_a), metric(rep_b)
        for col, label in enumerate(cols):
            ax = axes[row, col]
            d = rb[label] - ra[label]
            od = obs_b[label] - obs_a[label]
            lo, hi = np.percentile(d, [2.5, 97.5])
            p = (np.sum(d >= 0) + 1) / (args.replicates + 1)
            inside = (d >= lo) & (d <= hi)
            lo_x, hi_x = min(d.min(), 0.0), max(d.max(), 0.0)   # always show Δ = 0
            pad = 0.05 * (hi_x - lo_x)
            bins = np.linspace(lo_x - pad, hi_x + pad, 120)
            ax.hist(d[inside], bins=bins, color="#257de0", alpha=0.85, label="95% of resamples")
            ax.hist(d[~inside], bins=bins, color="#a8a8a8", label="outside the 95% CI")
            ax.axvline(od, color="black", lw=1.2, label="observed Δ")
            ax.axvline(lo, color="#257de0", lw=1, ls="--")
            ax.axvline(hi, color="#257de0", lw=1, ls="--", label="95% CI")
            if bins[0] <= 0 <= bins[-1]:
                ax.axvline(0, color="#d62728", lw=1.2, label="Δ = 0 (no difference)")
            ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
            ax.set_title(f"{mlabel} · {label}", fontsize=9)
            ax.text(0.02, 0.97, f"Δ = {od:+.3f}\nCI [{lo:+.3f}, {hi:+.3f}]\n{ptxt}", transform=ax.transAxes,
                    va="top", fontsize=7, bbox=dict(boxstyle="round", fc="white", ec="#cccccc"))
            ax.tick_params(labelsize=7)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
            ax.set_yticks([])
            if row == len(MODELS) - 1:
                ax.set_xlabel(f"Δ PPL ({NAMES.get(b, b)} − {NAMES.get(a, a)})", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    for ax in axes.flat:   # make sure the zero-line entry is in the legend even if the first panel lacks it
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h); labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False)
    fig.suptitle(f"Paired bootstrap ({args.replicates:,} resamples of the held-out documents), "
                 f"{args.budget} tokens per language", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    out = args.output or Path(f"figures/bootstrap_delta_{b}_vs_{a}_{args.budget}")
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200)
    print(f"Wrote {out}.pdf/.png")


if __name__ == "__main__":
    main()
