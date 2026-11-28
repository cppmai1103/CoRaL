"""Per-document held-out losses of every run evaluated in the paper setting (eval_wiki_sib200.py via
sh/eval/eval_ppl_paper.sh, <run>/ppl_paper/), gathered into ONE long table for statistical analysis (paired tests,
bootstrap over documents, mixed models).

One row per (run, held-out set, language, document). Documents are identified by example_id, identical across runs, so
runs pair on (dataset, language, example_id). Columns:
  model, method, method_paper (base/random/E/ERPC/ERPC+CN/...), budget (tokens per language: 5M/10M/20M/50M; "0" for
  the base model), seed, dataset, language, example_id,
  nll_sum           summed negative log-likelihood (nats) of the document's scored tokens
  tokens            number of scored tokens (the model's tokenizer: equal across runs of one model, not across models)
  bytes             UTF-8 bytes of the scored text (the normalized text, cut at --max-article-chars; same for every model)
  loss              nll_sum / tokens          (per-token loss; perplexity = exp(loss))
  bits_per_byte     nll_sum / ln 2 / bytes    (comparable across models)
Aggregates: per set and language, loss = sum(nll_sum) / sum(tokens) (never a mean of per-document losses) -- this is
what results.json reports, and the script checks it for every run.

The per-document byte counts are not in the per-document CSVs of earlier runs (written since 2026-11-28); they depend
only on the normalized text, so they are recomputed once from the cached held-out sets (data/eval_sets/, same loaders
and normalization as the evaluation) and checked against the per-language byte totals in results.json.

  python -m src.train_gpt2_from_scratch.collect_doc_losses      -> data/analysis/heldout_doc_losses.csv.gz
"""

import argparse
import csv
import gzip
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import src.train_gpt2_from_scratch.eval_wiki_sib200 as ev

DATASETS = ["wikipedia", "flores_wikibooks", "ntrex", "bible"]
LANGUAGES = ["burmese", "fil", "indo", "khmer", "malay", "thai", "vie"]
PAPER_NAME = {"base": "base", "random": "random", "edu": "E", "rr4": "ERPC", "rr5": "ERPC+CN", "cult": "CN",
              "avg5": "avg5", "rr4gem": "ERPC (Gemini labels)"}
RUN_RE = re.compile(r"^(?P<method>[a-z0-9]+)_50M_7languages(?:_budget(?P<budget>\d+M))?_ep1_seed(?P<seed>\d+)$")
csv.field_size_limit(sys.maxsize)


def document_bytes(args) -> dict[tuple[str, str, str], int]:
    """{(dataset, language, example_id): UTF-8 bytes of the scored text}, from the cached sets (cached to a CSV)."""
    cache = args.bytes_cache
    if cache.is_file():
        with cache.open(encoding="utf-8", newline="") as f:
            return {(r["dataset"], r["language"], r["example_id"]): int(r["bytes"]) for r in csv.DictReader(f)}
    ev.NORMALIZE_TEXT = True   # the paper setting (--normalize-text)
    ev.PROGRESS = False
    loaders = {"wikipedia": lambda l: ev.load_wikipedia(l, args.seed, args.num_samples, args.pilot_corpus_dir,
                                                        args.min_chars, args.eval_sets_dir),
               "bible": lambda l: ev.load_bible(l, args.eval_sets_dir),
               "ntrex": lambda l: ev.load_ntrex(l, args.eval_sets_dir),
               "flores_wikibooks": lambda l: ev.load_flores(l, args.eval_sets_dir, "wikibooks")}
    out = {}
    for dataset in DATASETS:
        for language in LANGUAGES:
            for ex in ev.normalized(dataset, language, loaders[dataset](language)):
                out[dataset, language, ex["example_id"]] = len(ex["text"][:args.max_article_chars].encode("utf-8"))
        print(f"  bytes: {dataset} done", file=sys.stderr)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "language", "example_id", "bytes"])
        for (d, l, e), b in sorted(out.items()):
            w.writerow([d, l, e, b])
    return out


def runs() -> list[tuple[str, str, str, str, Path]]:
    """(model, method, budget, seed, ppl_paper folder) of every evaluated run."""
    found = []
    for d in sorted(Path("checkpoints/hub_models").glob("*/ppl_paper/results.json")):
        found.append((d.parent.parent.name, "base", "0", "", d.parent))
    for d in sorted(Path("checkpoints/lora_cpt").glob("*/*/ppl_paper/results.json")):
        m = RUN_RE.match(d.parent.parent.name)
        if m:
            found.append((d.parent.parent.parent.name, m["method"], m["budget"] or "50M", m["seed"], d.parent))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("data/analysis/heldout_doc_losses.csv.gz"))
    parser.add_argument("--bytes-cache", type=Path, default=Path("data/analysis/heldout_doc_bytes.csv"))
    parser.add_argument("--eval-sets-dir", type=Path, default=Path("data/eval_sets"))
    parser.add_argument("--pilot-corpus-dir", type=Path, default=Path("data/pilot_corpus_7languages"))
    parser.add_argument("--seed", type=int, default=42, help="Wikipedia sample seed (eval_wiki_sib200 --seed)")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--min-chars", type=int, default=200)
    parser.add_argument("--max-article-chars", type=int, default=50_000)
    args = parser.parse_args()

    nbytes = document_bytes(args)
    found = runs()
    print(f"{len(found)} evaluated runs", file=sys.stderr)
    fields = ["model", "method", "method_paper", "budget", "seed", "dataset", "language", "example_id",
              "nll_sum", "tokens", "bytes", "loss", "bits_per_byte"]
    problems, n_rows = [], 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "wt", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=fields)
        w.writeheader()
        for model, method, budget, seed, folder in found:
            reported = {r["dataset"]: r["per_language"] for r in json.loads((folder / "results.json").read_text())}
            for dataset in DATASETS:
                for path in sorted((folder / dataset).glob("*.csv")):
                    language = path.stem
                    nll = tok = byt = 0
                    with path.open(encoding="utf-8", newline="") as f:
                        for r in csv.DictReader(f):
                            key = (dataset, language, r["example_id"])
                            b = int(r["text_bytes"]) if r.get("text_bytes") else nbytes.get(key)
                            if b is None:
                                problems.append(f"{folder}: no byte count for {key}"); continue
                            s, n = float(r["nll_sum"]), int(r["valid_target_tokens"])
                            nll += s; tok += n; byt += b; n_rows += 1
                            w.writerow({"model": model, "method": method, "method_paper": PAPER_NAME.get(method, method),
                                        "budget": budget, "seed": seed, "dataset": dataset, "language": language,
                                        "example_id": r["example_id"], "nll_sum": r["nll_sum"], "tokens": n,
                                        "bytes": b, "loss": f"{s / n:.6f}" if n else "",
                                        "bits_per_byte": f"{s / math.log(2) / b:.6f}" if b else ""})
                    # the documents must add up to what results.json reports for this set and language
                    rep = reported.get(dataset, {}).get(language)
                    if rep is None:
                        problems.append(f"{folder}: {dataset}/{language} not in results.json")
                    elif abs(nll / tok - rep["loss"]) > 1e-6 or byt != rep["text_bytes"]:
                        problems.append(f"{folder}: {dataset}/{language} documents give loss {nll / tok:.6f}, "
                                        f"bytes {byt}; results.json {rep['loss']:.6f}, {rep['text_bytes']}")
    print(f"Wrote {args.output}: {n_rows:,} rows from {len(found)} runs", file=sys.stderr)
    if problems:
        print(f"{len(problems)} CHECK FAILURES:", *problems[:20], sep="\n  ", file=sys.stderr)
        sys.exit(1)
    print("Check: every run's documents add up to its results.json (loss and bytes per set and language)", file=sys.stderr)


if __name__ == "__main__":
    main()
