"""Paper-style perplexity tables (Tables 1 and 2) from eval_wiki_sib200.py results.

Held-out sets as in the paper: Wikipedia, FLORES+ Wikibooks, NTREX-128, eBible (no Khmer). Per set, the perplexity is
the geometric mean over languages of each language's perplexity (= exp of the mean per-language loss); "Average" is
the geometric mean over the four sets. The per-language table is the geometric mean over the sets that cover the
language. Changes are relative to the first run (the base model).

    python -m src.train_gpt2_from_scratch.paper_ppl_tables --out-name ppl_paper --output budget_curve_ppl.md \\
        --run "base=checkpoints/hub_models/OLMo-1B-hf" \\
        --run "random 5M=checkpoints/lora_cpt/OLMo-1B-hf/random_50M_7languages_budget5M_ep1_seed42" ...

With --paper-model gemma|olmo, the paper's published 50M numbers (Table 1) are printed next to runs labelled
"base", "random 50M" and "rr4 50M", to check that the evaluation reproduces the paper's setting.
"""

import argparse
import json
import math
from pathlib import Path

SETS = [("wikipedia", "Wikipedia"), ("flores_wikibooks", "FLORES+ (Wikibooks)"), ("ntrex", "NTREX"), ("bible", "eBible")]
LANGS = [("indo", "ind"), ("vie", "vie"), ("thai", "tha"), ("malay", "zsm"), ("fil", "fil"), ("khmer", "khm"),
         ("burmese", "mya")]
# Paper Table 1 (50M tokens per language): base, random, ERPC (= rr4), per set and Average
PAPER = {
    "gemma": {"base": [9.72, 15.14, 13.71, 11.53, 12.35], "random 50M": [9.51, 13.52, 11.76, 11.27, 11.43],
              "rr4 50M": [9.42, 13.18, 11.75, 11.09, 11.28]},
    "olmo": {"base": [6.56, 7.17, 6.69, 6.75, 6.79], "random 50M": [5.39, 5.19, 4.77, 5.67, 5.25],
             "rr4 50M": [5.36, 4.94, 4.86, 5.52, 5.16]},
}


def geomean(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def load_losses(run_dir: Path, out_name: str) -> dict[str, dict[str, float]]:
    """{set: {language: loss}} from <run_dir>/<out_name>/results.json."""
    path = run_dir / out_name / "results.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    losses = {}
    for r in json.loads(path.read_text(encoding="utf-8")):
        if r["dataset"] in dict(SETS):
            losses[r["dataset"]] = {lang: v["loss"] for lang, v in r["per_language"].items()}
    missing = [s for s, _ in SETS if s not in losses]
    if missing:
        raise SystemExit(f"{path}: no results for {missing}")
    return losses


def fmt(value: float, base: float | None) -> str:
    if base is None:
        return f"{value:.2f}"
    return f"{value:.2f} ({100 * (value / base - 1):+.1f}%)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, metavar="LABEL=DIR",
                        help="A run (its folder holds <out-name>/results.json); the first is the base model")
    parser.add_argument("--out-name", default="ppl_paper")
    parser.add_argument("--title", default="Held-out perplexity")
    parser.add_argument("--paper-model", choices=sorted(PAPER), default=None)
    parser.add_argument("--output", type=Path, default=None, help="Markdown file (default: print only)")
    args = parser.parse_args()

    runs = []
    for spec in args.run:
        label, _, directory = spec.partition("=")
        runs.append((label.strip(), load_losses(Path(directory.strip()), args.out_name)))

    # per set: geometric mean over languages of exp(loss) = exp(mean loss)
    table1 = {label: [math.exp(sum(l.values()) / len(l)) for l in (losses[s] for s, _ in SETS)] for label, losses in runs}
    for label in table1:
        table1[label].append(geomean(table1[label]))
    table2 = {label: {lang: geomean([math.exp(losses[s][lang]) for s, _ in SETS if lang in losses[s]])
                      for lang, _ in LANGS}
              for label, losses in runs}
    base = runs[0][0]

    lines = [f"# {args.title}", "",
             "Perplexity, geometric mean over languages per set; Average = geometric mean over the four sets "
             f"(paper, Table 1). In brackets: change from `{base}`. Perplexities are per token: compare only runs of the "
             "same base model.", "",
             "| Run | " + " | ".join(name for _, name in SETS) + " | Average |",
             "|---|" + "---|" * (len(SETS) + 1)]
    for label, values in table1.items():
        ref = None if label == base else table1[base]
        lines.append(f"| {label} | " + " | ".join(fmt(v, None if ref is None else ref[i]) for i, v in enumerate(values)) + " |")

    if args.paper_model:
        paper = PAPER[args.paper_model]
        lines += ["", f"## Reproduction check against the paper (Table 1, {args.paper_model})", "",
                  "| Run | " + " | ".join(name for _, name in SETS) + " | Average |", "|---|" + "---|" * (len(SETS) + 1)]
        for label in paper:
            if label in table1:
                lines.append(f"| {label} (here) | " + " | ".join(f"{v:.2f}" for v in table1[label]) + " |")
                lines.append(f"| {label} (paper) | " + " | ".join(f"{v:.2f}" for v in paper[label]) + " |")

    lines += ["", "## Per language (geometric mean over the sets that cover it; paper, Table 2)", "",
              "| Run | " + " | ".join(code for _, code in LANGS) + " |", "|---|" + "---|" * len(LANGS)]
    for label, per_lang in table2.items():
        lines.append(f"| {label} | " + " | ".join(
            fmt(per_lang[lang], None if label == base else table2[base][lang]) for lang, _ in LANGS) + " |")

    text = "\n".join(lines) + "\n"
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
