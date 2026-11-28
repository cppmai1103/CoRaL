"""Significance of a method vs the random baseline on the held-out sets (paper setting), from the per-document losses
(data/analysis/heldout_doc_losses.csv.gz, collect_doc_losses.py). Same model, same documents: the comparison is paired.

1. Paired bootstrap (the main test). Resample documents with replacement within each (set, language) -- the SAME
   resample for both methods -- and recompute the paper's metric exactly: per (set, language) loss = sum(nll) /
   sum(tokens); per set perplexity = geometric mean over languages; Average = geometric mean over the sets.
   Reported: the observed difference, its 95% percentile interval, and the one-sided p-value
   P(method is not better than random) = share of resamples with difference >= 0 (with the +1 correction).
2. Per-document paired tests (documents are the independent units): paired t-test and Wilcoxon signed-rank on the
   per-document loss difference d = loss_method - loss_random (per-token loss of each document), per set and over all.
3. For comparison only: a t-test run on bootstrap REPLICATES (B paired perplexities), at several B. Its p-value
   shrinks as B grows -- the replicates are not independent observations -- so it is not a valid test.

  PYTHONPATH=.scratch/pylib python -m src.train_gpt2_from_scratch.significance --budget 50M --method rr4
  -> figures/significance_<method>_vs_random_<budget>.txt
"""

import argparse
import csv
import gzip
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

SETS = [("wikipedia", "Wikipedia"), ("flores_wikibooks", "FLORES+"), ("ntrex", "NTREX"), ("bible", "eBible")]
MODELS = [("gemma-3-1b-pt", "Gemma-3-1B"), ("OLMo-1B-hf", "OLMo-1B")]
NAMES = {"random": "random", "edu": "E", "rr4": "ERPC", "rr5": "ERPC+CN"}


def load(path: Path, model: str, budget: str, seed: str, methods: list[str]) -> dict:
    """{(dataset, language): {example_id: {method: (nll_sum, tokens)}}} for one model, budget and seed."""
    out = defaultdict(lambda: defaultdict(dict))
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] == model and r["budget"] == budget and r["seed"] == seed and r["method"] in methods:
                out[r["dataset"], r["language"]][r["example_id"]][r["method"]] = (float(r["nll_sum"]), int(r["tokens"]))
    return out


def cells_arrays(data: dict, a: str, b: str) -> dict:
    """{(dataset, language): (nll_a, nll_b, tokens)} as arrays over the documents scored by both methods."""
    out = {}
    for key, docs in data.items():
        both = [d for d in docs.values() if a in d and b in d]
        if not both:
            continue
        na = np.array([d[a][0] for d in both]); nb = np.array([d[b][0] for d in both])
        ta = np.array([d[a][1] for d in both]); tb = np.array([d[b][1] for d in both])
        if not np.array_equal(ta, tb):
            raise SystemExit(f"{key}: token counts differ between {a} and {b} (not the same model/text?)")
        out[key] = (na, nb, ta)
    return out


def metric(cell_loss: dict) -> dict:
    """{set label: perplexity, 'Average': ...} from {(dataset, language): loss} (arrays allowed: one per replicate)."""
    res = {}
    for ds, label in SETS:
        losses = [v for (d, _), v in cell_loss.items() if d == ds]
        res[label] = np.exp(np.mean(losses, axis=0))
    res["Average"] = np.exp(np.mean([np.log(res[label]) for _, label in SETS], axis=0))
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", type=Path, default=Path("data/analysis/heldout_doc_losses.csv.gz"))
    parser.add_argument("--method", default="rr4")
    parser.add_argument("--baseline", default="random")
    parser.add_argument("--budget", default="50M")
    parser.add_argument("--seed", default="42")
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--rng-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    a, b = args.baseline, args.method
    out = [f"{NAMES.get(b, b)} vs {NAMES.get(a, a)}, {args.budget} tokens per language, training seed {args.seed}; "
           f"paired over the same held-out documents (paper setting). Difference = {NAMES.get(b, b)} - {NAMES.get(a, a)} "
           "(negative: the method is better).", ""]

    for model, mlabel in MODELS:
        cells = cells_arrays(load(args.table, model, args.budget, args.seed, [a, b]), a, b)
        if len(cells) < 20:
            out += [f"{mlabel}: missing runs ({len(cells)} set/language cells)", ""]; continue
        rng = np.random.default_rng(args.rng_seed)
        n_docs = sum(len(v[2]) for v in cells.values())

        # 1. paired bootstrap of the paper metric
        obs_a = metric({k: v[0].sum() / v[2].sum() for k, v in cells.items()})
        obs_b = metric({k: v[1].sum() / v[2].sum() for k, v in cells.items()})
        rep_a, rep_b = {}, {}
        for k, (na, nb, t) in cells.items():
            idx = rng.integers(0, len(t), size=(args.replicates, len(t)))
            tt = t[idx].sum(1)
            rep_a[k], rep_b[k] = na[idx].sum(1) / tt, nb[idx].sum(1) / tt
        ra, rb = metric(rep_a), metric(rep_b)
        out += [f"== {mlabel} ({n_docs:,} documents, {len(cells)} set/language cells)", "",
                f"1. Paired bootstrap ({args.replicates:,} resamples of documents within each set and language)",
                f"{'':10}{NAMES.get(a, a):>9}{NAMES.get(b, b):>9}{'diff':>9}{'diff %':>8}   95% CI of diff        p (one-sided)"]
        for label in [l for _, l in SETS] + ["Average"]:
            d = rb[label] - ra[label]
            lo, hi = np.percentile(d, [2.5, 97.5])
            p = (np.sum(d >= 0) + 1) / (args.replicates + 1)
            od = obs_b[label] - obs_a[label]
            out.append(f"{label:10}{obs_a[label]:9.3f}{obs_b[label]:9.3f}{od:+9.3f}{100 * od / obs_a[label]:+7.2f}%   "
                       f"[{lo:+.3f}, {hi:+.3f}]      {p:.4f}{'  *' if p < 0.05 else ''}")

        # 2. per-document paired tests on the per-token loss difference
        out += ["", f"2. Per-document paired tests, d = loss({NAMES.get(b, b)}) - loss({NAMES.get(a, a)}) per document "
                    "(nats per token)",
                f"{'':10}{'docs':>6}{'mean d':>10}{'t':>8}{'p (t-test)':>12}{'p (Wilcoxon)':>14}{'method better in':>18}"]
        groups = [(label, [k for k in cells if k[0] == ds]) for ds, label in SETS] + [("All", list(cells))]
        for label, keys in groups:
            d = np.concatenate([cells[k][1] / cells[k][2] - cells[k][0] / cells[k][2] for k in keys])
            t = stats.ttest_1samp(d, 0.0)
            w = stats.wilcoxon(d)
            out.append(f"{label:10}{len(d):6d}{d.mean():+10.4f}{t.statistic:8.2f}{t.pvalue:12.2e}{w.pvalue:14.2e}"
                       f"{100 * np.mean(d < 0):16.1f} %")

        # 3. the invalid version: t-test on bootstrap replicates, for several B
        out += ["", "3. NOT VALID, shown for comparison: paired t-test on B bootstrap replicates of the Average",
                "   (the p-value depends on B, which is arbitrary; the replicates are not independent observations)"]
        for B in (100, 1_000, 10_000):
            t = stats.ttest_rel(rb["Average"][:B], ra["Average"][:B])
            out.append(f"   B = {B:>6,}: t = {t.statistic:8.2f}, p = {t.pvalue:.2e}")
        out.append("")

    text = "\n".join(out)
    print(text)
    path = args.output or Path(f"figures/significance_{b}_vs_{a}_{args.budget}.txt")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    print(f"Wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
