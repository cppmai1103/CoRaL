"""Token-budget curve against the base model: change in held-out perplexity from the untrained base model, random vs
rr4 (ERPC), at each budget; one panel per model, both on the same y-axis (perplexities are per token under each
model's tokenizer). Paper setting: Average = geometric mean over the four sets of the per-set geometric mean over
languages (paper_ppl_tables.py). Negative = better than the base model.

  python -m src.train_gpt2_from_scratch.plot_budget_vs_base --output figures/budget_curve_vs_base
  -> .pdf / .png, and the plotted values in .csv     (--metric relative: % of the base model's perplexity)
"""

import argparse
import csv
from pathlib import Path

from src.train_gpt2_from_scratch.plot_budget_delta import BUDGETS, MODELS, average_ppl, run_dir

METHODS = [("random", "Random", "#a8a8a8"), ("rr4", "ERPC", "#257de0")]   # baseline in neutral grey, ERPC in slot 1
INK, INK_2, GRID, BASELINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("figures/budget_curve_vs_base"), help="Path without extension")
    parser.add_argument("--out-name", default="ppl_paper")
    parser.add_argument("--metric", choices=["absolute", "relative"], default="absolute")
    args = parser.parse_args()
    absolute = args.metric == "absolute"

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    rows, delta = [], {}
    for model, label in MODELS:
        base = average_ppl(Path("checkpoints/hub_models") / model, args.out_name)
        for b in BUDGETS:
            for method, name, _ in METHODS:
                ppl = average_ppl(run_dir(model, method, b), args.out_name)
                delta[label, b, method] = ppl - base if absolute else 100 * (ppl / base - 1)
                rows.append({"model": label, "budget": b, "method": name, "base_avg_ppl": f"{base:.4f}",
                             "avg_ppl": f"{ppl:.4f}", "delta_ppl": f"{ppl - base:.4f}",
                             "delta_percent": f"{100 * (ppl / base - 1):.3f}"})

    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": BASELINE,
                         "xtick.color": INK_2, "ytick.color": INK_2, "axes.labelcolor": INK_2})
    # one shared y-axis for both panels, so bar heights compare across models
    fig, axes = plt.subplots(1, len(MODELS), figsize=(6.8, 2.4), sharey=True)   # full ACL page width (figure*)
    low = min(delta.values())
    width, gap = 0.32, 0.12
    fmt_value, fmt_tick = ("{:.2f}", "{:.1f}") if absolute else ("{:.1f}", "{:.0f}")
    for ax, (_, label) in zip(axes, MODELS):
        for i, (method, name, color) in enumerate(METHODS):
            xs = [k + (i - 0.5) * (width + gap) for k in range(len(BUDGETS))]
            ys = [delta[label, b, method] for b in BUDGETS]
            bars = ax.bar(xs, ys, width, color=color, label=name, zorder=3)
            for bar, y in zip(bars, ys):
                ax.annotate(fmt_value.format(y).replace("-", "−"), (bar.get_x() + bar.get_width() / 2, y),
                            xytext=(0, -2), textcoords="offset points", ha="center", va="top", fontsize=6.5, color=INK)
        ax.set_ylim(low * 1.12, 0)
        ax.axhline(0, color=BASELINE, linewidth=0.8, zorder=2)
        ax.set_xticks(range(len(BUDGETS)), BUDGETS)
        ax.set_xlabel("Training tokens per language")
        ax.set_title(label, fontsize=9, color=INK)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt_tick.format(v).replace("-", "−")))
        ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
        ax.tick_params(length=0)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Δ PPL (method − base)" + ("" if absolute else ", %"))
    axes[0].legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK, handlelength=1.0)
    fig.tight_layout(pad=0.3, w_pad=1.5)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.output.with_suffix(f".{ext}"), dpi=300)
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['model']:11s} {r['budget']:>4s} {r['method']:6s} base {float(r['base_avg_ppl']):6.3f}  "
              f"{float(r['avg_ppl']):6.3f}  delta {float(r['delta_ppl']):+.3f} ({float(r['delta_percent']):+.2f}%)")
    print(f"Wrote {args.output}.pdf/.png/.csv")


if __name__ == "__main__":
    main()
