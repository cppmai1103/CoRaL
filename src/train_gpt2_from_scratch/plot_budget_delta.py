"""Bar chart of the token-budget curve: difference in held-out perplexity, rr4 (ERPC) - random, at each budget, one bar
per model (--metric absolute, the default: perplexity points; --metric relative: (rr4 / random - 1) x 100, %) (paper setting: Average = geometric mean over the four sets of the per-set geometric mean over
languages, as in paper_ppl_tables.py). Negative = rr4 better.

  python -m src.train_gpt2_from_scratch.plot_budget_delta --output figures/budget_curve_delta
  -> figures/budget_curve_delta.pdf / .png, and the plotted values in figures/budget_curve_delta.csv
"""

import argparse
import csv
import math
from pathlib import Path

from src.train_gpt2_from_scratch.paper_ppl_tables import SETS, geomean, load_losses

MODELS = [("gemma-3-1b-pt", "Gemma-3-1B"), ("OLMo-1B-hf", "OLMo-1B")]
BUDGETS = ["5M", "10M", "20M", "50M"]
COLORS = ["#257de0", "#f47230"]   # categorical slots 1-2 (blue, orange), fixed order
INK, INK_2, GRID, BASELINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def run_dir(model: str, method: str, budget: str) -> Path:
    suffix = "" if budget == "50M" else f"_budget{budget}"   # 50M = the whole selection (the paper's runs)
    return Path("checkpoints/lora_cpt") / model / f"{method}_50M_7languages{suffix}_ep1_seed42"


def average_ppl(directory: Path, out_name: str) -> float:
    losses = load_losses(directory, out_name)
    return geomean([math.exp(sum(losses[s].values()) / len(losses[s])) for s, _ in SETS])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("figures/budget_curve_delta"), help="Path without extension")
    parser.add_argument("--out-name", default="ppl_paper")
    parser.add_argument("--metric", choices=["absolute", "relative"], default="absolute")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    rows, delta = [], {}
    for model, label in MODELS:
        for b in BUDGETS:
            rnd = average_ppl(run_dir(model, "random", b), args.out_name)
            rr4 = average_ppl(run_dir(model, "rr4", b), args.out_name)
            delta[label, b] = rr4 - rnd if args.metric == "absolute" else 100 * (rr4 / rnd - 1)
            rows.append({"model": label, "budget": b, "random_avg_ppl": f"{rnd:.4f}", "rr4_avg_ppl": f"{rr4:.4f}",
                         "delta_ppl": f"{rr4 - rnd:.4f}", "delta_percent": f"{100 * (rr4 / rnd - 1):.3f}"})
    absolute = args.metric == "absolute"
    fmt_value, fmt_tick = ("{:.3f}", "{:.2f}") if absolute else ("{:.2f}", "{:.1f}")

    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": BASELINE,
                         "xtick.color": INK_2, "ytick.color": INK_2, "axes.labelcolor": INK_2})
    fig, ax = plt.subplots(figsize=(3.4, 2.3))   # one ACL column
    width, gap = 0.3, 0.13
    for i, (_, label) in enumerate(MODELS):
        xs = [k + (i - 0.5) * (width + gap) for k in range(len(BUDGETS))]
        ys = [delta[label, b] for b in BUDGETS]
        bars = ax.bar(xs, ys, width, color=COLORS[i], label=label, zorder=3)
        for bar, y in zip(bars, ys):
            # value under the bar end (bars point down)
            ax.annotate(fmt_value.format(y).replace("-", "\u2212"), (bar.get_x() + bar.get_width() / 2, min(y, 0)),
                        xytext=(0, -2), textcoords="offset points", ha="center", va="top", fontsize=6, color=INK)
    ax.axhline(0, color=BASELINE, linewidth=0.8, zorder=2)
    ax.set_xticks(range(len(BUDGETS)), [f"{b}" for b in BUDGETS])
    ax.set_xlabel("Training tokens per language")
    ax.set_ylabel("Δ PPL (ERPC − Random)" + ("" if absolute else ", %"))
    low = min(delta.values())
    ax.set_ylim(low * 1.25, abs(low) * 0.08)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt_tick.format(v).replace("-", "\u2212")))
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.tick_params(length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK, handlelength=1.0)
    fig.tight_layout(pad=0.3)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.output.with_suffix(f".{ext}"), dpi=300)
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['model']:11s} {r['budget']:>4s}  random {float(r['random_avg_ppl']):6.3f}  rr4 "
              f"{float(r['rr4_avg_ppl']):6.3f}  delta {float(r['delta_ppl']):+.3f} ({float(r['delta_percent']):+.2f}%)")
    print(f"Wrote {args.output}.pdf/.png/.csv")


if __name__ == "__main__":
    main()
