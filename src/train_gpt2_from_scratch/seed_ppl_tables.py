"""Held-out perplexity over several training seeds: mean +- std per method, in the paper's Table 1 / Table 2 form.

Each run folder holds <out-name>/results.json from eval_wiki_sib200.py (sh/eval/eval_ppl_paper.sh), as for
paper_ppl_tables.py, whose definitions this uses: per set, perplexity = geometric mean over languages of exp(loss);
Average = geometric mean over the four sets; per language = geometric mean over the sets that cover it.

  python -m src.train_gpt2_from_scratch.seed_ppl_tables --base checkpoints/hub_models/OLMo-1B-hf \\
      --method "random=R/random_50M_7languages_budget10M_ep1_seed42,R/..._seed43,R/..._seed44" \\
      --method "rr4=R/rr4_50M_7languages_budget10M_ep1_seed42,..." --reference random --output R/seeds_10M_ppl.md

Runs of a method are listed in seed order; seed i of every method is paired with seed i of --reference for the
paired differences (the same training seed; for the random baseline, the seed also draws its documents). Runs
without results are skipped with a warning, so the tables can be built while runs are still being evaluated.
"""

import argparse
import math
import statistics
import sys
from pathlib import Path

from src.train_gpt2_from_scratch.paper_ppl_tables import LANGS, SETS, geomean, load_losses


def run_scores(run_dir: Path, out_name: str) -> dict[str, float] | None:
    """{set label / 'Average' / language code: perplexity}, or None when the run has no results yet."""
    if not (run_dir / out_name / "results.json").is_file():
        print(f"warning: no results yet for {run_dir}, skipped", file=sys.stderr)
        return None
    losses = load_losses(run_dir, out_name)
    scores = {label: math.exp(sum(losses[s].values()) / len(losses[s])) for s, label in SETS}
    scores["Average"] = geomean([scores[label] for _, label in SETS])
    for lang, code in LANGS:
        scores[code] = geomean([math.exp(losses[s][lang]) for s, _ in SETS if lang in losses[s]])
    return scores


def mean_std(xs: list[float]) -> str:
    if not xs:
        return "-"
    if len(xs) == 1:
        return f"{xs[0]:.2f} (n=1)"
    return f"{statistics.mean(xs):.2f} ± {statistics.stdev(xs):.2f}" + ("" if len(xs) == 3 else f" (n={len(xs)})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True, help="The untrained base model's folder")
    parser.add_argument("--method", action="append", required=True, metavar="LABEL=DIR,DIR,...",
                        help="A method and its runs, one per seed, in seed order")
    parser.add_argument("--reference", default=None, help="Method label the others are compared with (paired by seed)")
    parser.add_argument("--seeds", default="42,43,44", help="Seed labels of the run positions (for the per-seed table)")
    parser.add_argument("--out-name", default="ppl_paper")
    parser.add_argument("--title", default="Held-out perplexity over training seeds")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    base = run_scores(args.base, args.out_name)
    if base is None:
        raise SystemExit(f"no results for the base model {args.base}")
    seeds = args.seeds.split(",")
    methods: dict[str, list[dict[str, float] | None]] = {}
    for spec in args.method:
        label, _, dirs = spec.partition("=")
        methods[label.strip()] = [run_scores(Path(d.strip()), args.out_name) for d in dirs.split(",") if d.strip()]
    if args.reference and args.reference not in methods:
        raise SystemExit(f"--reference {args.reference} is not one of the methods {list(methods)}")

    set_cols = [label for _, label in SETS] + ["Average"]
    lang_cols = [code for _, code in LANGS]
    out = [f"# {args.title}", "",
           "Perplexity (lower is better), mean ± sample standard deviation over training seeds "
           f"({', '.join(seeds)} unless n says otherwise). Per set: geometric mean over languages; Average: geometric "
           "mean over the four sets (paper, Table 1). In brackets: change of the mean from the base model.", ""]

    def table(cols: list[str], heading: str) -> None:
        out.extend([f"## {heading}", "", "| Method | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|",
                    "| base | " + " | ".join(f"{base[c]:.2f}" for c in cols) + " |"])
        for label, runs in methods.items():
            cells = []
            for c in cols:
                xs = [r[c] for r in runs if r]
                cell = mean_std(xs)
                if xs:
                    cell += f" ({100 * (statistics.mean(xs) / base[c] - 1):+.1f}%)"
                cells.append(cell)
            out.append(f"| {label} | " + " | ".join(cells) + " |")
        out.append("")

    table(set_cols, "Per evaluation set (paper, Table 1)")
    table(lang_cols, "Per language (geometric mean over the sets that cover it; paper, Table 2)")

    out.extend(["## Average perplexity per seed", "", "| Method | " + " | ".join(f"seed {s}" for s in seeds) + " |",
                "|---" * (len(seeds) + 1) + "|"])
    for label, runs in methods.items():
        cells = [f"{runs[i]['Average']:.3f}" if i < len(runs) and runs[i] else "-" for i in range(len(seeds))]
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out.append("")

    if args.reference:
        ref = methods[args.reference]
        out.extend([f"## Paired by seed: method - {args.reference}", "",
                    f"Mean ± std over seeds of the relative difference in perplexity from {args.reference} with the "
                    "same seed (negative = better), and in how many seeds the method is better.", "",
                    "| Method | " + " | ".join(set_cols) + " |", "|---" * (len(set_cols) + 1) + "|"])
        for label, runs in methods.items():
            if label == args.reference:
                continue
            pairs = [(r, q) for r, q in zip(runs, ref) if r and q]
            cells = []
            for c in set_cols:
                d = [100 * (r[c] / q[c] - 1) for r, q in pairs]
                if not d:
                    cells.append("-")
                    continue
                spread = f" ± {statistics.stdev(d):.1f}" if len(d) > 1 else ""
                cells.append(f"{statistics.mean(d):+.1f}%{spread} ({sum(x < 0 for x in d)}/{len(d)})")
            out.append(f"| {label} | " + " | ".join(cells) + " |")
        out.append("")

    text = "\n".join(out)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
