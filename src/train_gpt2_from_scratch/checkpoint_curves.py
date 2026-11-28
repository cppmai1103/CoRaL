"""Benchmark scores and validation loss along training, from the intermediate checkpoints of LoRA runs.

A run trained with continue_pretrain_lora.py --save-checkpoints N has <run>/checkpoints/step<NNNNNN>/ (checkpoint.json:
step, fraction of training, tokens consumed); sh/pipelines/submit_checkpoint_eval.sh evaluates each into
<checkpoint>/<eval-name>/ and the final model into <run>/<eval-name>/. This collects, per run, every point that has
results -- the untrained --base model at 0 tokens, each checkpoint, the final model -- and writes to --output-dir:

    checkpoint_curves.csv   one row per run x point x benchmark (macro-average over languages, % or chrF++/spBLEU)
    checkpoint_curves.md    one table per benchmark (and overall = core benchmarks): rows = points, columns = runs
    checkpoint_curves.png   one panel per benchmark + overall + validation loss (macro over languages, from
                            <run>/eval_log.csv), x = training tokens, one line per run

    python -m src.train_gpt2_from_scratch.checkpoint_curves \\
        --runs random=checkpoints/lora_cpt/Qwen2.5-0.5B/random_100M_7languages_ep1_seed42 \\
               wavg5=checkpoints/lora_cpt/Qwen2.5-0.5B/wavg5_100M_7languages_ep1_seed42 \\
        --base checkpoints/lora_cpt/Qwen2.5-0.5B/base/lm_eval_all_5shot --eval-name lm_eval_all_5shot \\
        --output-dir checkpoints/lora_cpt/Qwen2.5-0.5B/checkpoint_curves_100M
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from src.train_gpt2_from_scratch.eval_lm_harness import CORE, GENERATION, macro
from src.train_gpt2_from_scratch.plot_lm_harness import AXIS, BENCHMARKS, GRID, INK, MARKERS, MUTED, SERIES, SURFACE


def read_summary(folder: Path) -> list[dict]:
    with (folder / "summary.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["score"] = float(r["score"]) if r["score"] not in ("", "None") else None
    return rows


def scale(bench: str, value: float) -> float:
    return value if bench in GENERATION else 100 * value  # accuracy in %, generation metrics already 0-100


def run_points(run_dir: Path, eval_name: str, base: Path | None) -> list[dict]:
    """Points with benchmark results: {label, step, fraction, tokens, scores: {benchmark | 'overall': value}}."""
    points = []
    if base and (base / "summary.csv").is_file():
        points.append({"label": "base", "step": 0, "fraction": 0.0, "tokens": 0, "folder": base})
    for info in sorted(run_dir.glob("checkpoints/step*/checkpoint.json")):
        c = json.loads(info.read_text(encoding="utf-8"))
        points.append({"label": f"{c['fraction']:.0%}", "step": c["step"], "fraction": c["fraction"],
                       "tokens": c["tokens_consumed"], "folder": info.parent / eval_name})
    results = run_dir / "results.json"
    if results.is_file():
        run = json.loads(results.read_text(encoding="utf-8")).get("run", {})
        points.append({"label": "final", "step": run.get("steps"), "fraction": 1.0,
                       "tokens": run.get("tokens_consumed"), "folder": run_dir / eval_name})
    out = []
    for p in points:
        if not (p["folder"] / "summary.csv").is_file():
            print(f"  no results yet: {p['folder']}")
            continue
        per_bench, overall = macro(read_summary(p["folder"]))
        p["scores"] = {b: scale(b, v) for b, v in per_bench.items()}
        if overall is not None:
            p["scores"]["overall"] = 100 * overall
        out.append(p)
    return out


def validation_curve(run_dir: Path) -> list[tuple[int, float]]:
    """(tokens consumed, macro validation loss over languages) at every validation of the run."""
    by_step = defaultdict(list)
    path = run_dir / "eval_log.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "validation":
                by_step[(int(r["step"]), int(r["tokens_consumed"]))].append(float(r["loss"]))
    return sorted((tokens, sum(v) / len(v)) for (_, tokens), v in by_step.items())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, metavar="LABEL=RUN_DIR", help="In legend/color order")
    parser.add_argument("--base", type=Path, default=None, help="Eval folder of the untrained model (point at 0 tokens)")
    parser.add_argument("--eval-name", default="lm_eval_all_5shot")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    runs, curves = {}, {}
    for item in args.runs:
        label, _, folder = item.partition("=")
        runs[label] = run_points(Path(folder), args.eval_name, args.base)
        curves[label] = validation_curve(Path(folder))
    benches = list(dict.fromkeys(b for pts in runs.values() for p in pts for b in p["scores"] if b != "overall"))
    if any("overall" in p["scores"] for pts in runs.values() for p in pts):
        benches.append("overall")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with (args.output_dir / "checkpoint_curves.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "point", "step", "fraction", "tokens", "benchmark", "score"])
        for label, pts in runs.items():
            for p in pts:
                for b in benches:
                    if b in p["scores"]:
                        w.writerow([label, p["label"], p["step"], f"{p['fraction']:.3f}", p["tokens"], b,
                                    f"{p['scores'][b]:.2f}"])

    lines = ["# Benchmark scores along training", "",
             f"Macro-average over languages of `{args.eval_name}` (accuracy in %, FLORES+ chrF++/spBLEU on 0-100) at "
             "each saved checkpoint; tokens = training tokens consumed so far (model tokenizer). Overall = core "
             "benchmarks only. Base = the untrained model.", ""]
    for b in benches:
        title = "Overall (core)" if b == "overall" else BENCHMARKS.get(b, (b, None))[0]
        keys = sorted({(p["fraction"], p["label"]) for pts in runs.values() for p in pts})
        lines += [f"## {title}", "", "| point | " + " | ".join(runs) + " |", "|---|" + "---|" * len(runs)]
        for frac, point in keys:
            cells = []
            for label, pts in runs.items():
                p = next((p for p in pts if p["label"] == point and b in p["scores"]), None)
                cells.append("" if p is None else f"{p['scores'][b]:.2f} ({p['tokens'] / 1e6:,.0f}M tok)")
            lines.append(f"| {point} | " + " | ".join(cells) + " |")
        lines.append("")
    (args.output_dir / "checkpoint_curves.md").write_text("\n".join(lines), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "sans-serif"

    panels = benches + (["validation_loss"] if any(curves.values()) else [])
    cols = 3
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 4.0 * rows + 0.6), facecolor=SURFACE, squeeze=False)
    for ax, panel in zip(axes.flat, panels):
        for i, (label, pts) in enumerate(runs.items()):
            if panel == "validation_loss":
                xy = curves[label]
            else:
                xy = [(p["tokens"], p["scores"][panel]) for p in pts if panel in p["scores"]]
            if xy:
                ax.plot([x / 1e6 for x, _ in xy], [y for _, y in xy], color=SERIES[i % len(SERIES)],
                        marker=MARKERS[i % len(MARKERS)], linewidth=2, markersize=8, markeredgewidth=1.5,
                        markeredgecolor=SURFACE, label=label)
        if panel == "validation_loss":
            title, ylabel = "Validation loss (macro over languages)", "loss"
        elif panel == "overall":
            title, ylabel = "Overall (core benchmarks)", "accuracy (%)"
        else:
            title, chance = BENCHMARKS.get(panel, (panel, None))
            ylabel = "score (0-100)" if panel in GENERATION else "accuracy (%)"
            if chance:
                ax.axhline(chance, color=AXIS, linewidth=1, zorder=1)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("training tokens (M)", color=MUTED, fontsize=9)
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.tick_params(colors=MUTED, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=max(len(labels), 1), frameon=False, fontsize=10,
               labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=3.0, h_pad=2.5)
    fig.savefig(args.output_dir / "checkpoint_curves.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)
    n_points = {label: len(pts) for label, pts in runs.items()}
    print(f"Wrote checkpoint_curves.{{csv,md,png}} to {args.output_dir} (points with results: {n_points})")


if __name__ == "__main__":
    main()
