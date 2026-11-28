"""Wikipedia and SIB-200 loss/perplexity evaluation of the GPT-2 pilot checkpoints
(docs/04_wikipedia_sib200_evaluation.md).

Unlike eval_downstream.py (zero-shot task accuracy), this measures ordinary, unweighted
next-token loss/perplexity -- the same metric used throughout this project -- on two corpora
independent of the pilot corpus:

  wikipedia  wikimedia/wikipedia  20231101 dump, 1,000 randomly sampled ELIGIBLE articles per
             language (fil->tl, indo->id, khmer->km, malay->ms, thai->th, vie->vi, burmese->my), after
             rejecting empty/too-short/list-navigation-like text (section 2's cleaning criteria;
             see is_eligible_wikipedia_article's docstring for the exact, documented heuristic)
             and excluding any article whose exact text (sha256 of the stripped string, same
             text_hash() as extract_corpus.py) appears anywhere in data/pilot_corpus/<language>.csv
             -- the union of every document any compared model could have trained on.
  sib200     Davlan/sib200        ALL 1,004 sentences/language (train+dev+test pooled, 701+99+204
             per the SIB-200 paper's Table 1), used purely as TEXT -- topic labels only group
             results afterward, never a model target.

Scoring (protocol section 4): one EOS token prepended to context (matching how this GPT-2 was
trained -- documents start right after an EOS), then a sliding window over the content tokens so
every long Wikipedia article is scored fully without truncation: each window re-uses the previous
window's tail tokens purely as unscored context and only the new tokens at the end of each window
are scored as targets, so every content token is counted exactly once regardless of article
length (--stride, default half the model's context window). SIB-200 sentences are short enough
that this reduces to a single window per sentence. Group-level loss is the SUM of per-document
negative log-likelihoods divided by the SUM of per-document valid-target-token counts (never an
average of per-document perplexities -- protocol section 4's explicit warning).

Pragmatic deviation from the protocol text: articles longer than --max-article-chars (default
50,000, well above the p99 length) are truncated before scoring, to bound worst-case runtime
against the rare pathologically long article (one sampled Khmer article was 714,766 characters).

Per --run-dir, writes <run-dir>/wiki_sib200_eval/wikipedia/<language>.csv and
<run-dir>/wiki_sib200_eval/sib200/<language>.csv (one row per example: model_id, training_seed,
dataset, dataset_revision, language, example_id, original_split, topic, source_url, nll_sum,
valid_target_tokens -- protocol section 5's exact per-example schema), plus results.json/
summary.md (loss/PPL per language, per SIB-200 topic, and pooled; loss difference vs. the first
--run-dir, treated as the random baseline). With several --run-dir values, also writes a
side-by-side comparison table.

Bits per byte (summed NLL / ln 2 / UTF-8 bytes of the scored text) is reported next to loss/PPL: loss and PPL
are per TOKEN and only comparable between models with the same tokenizer; bits per byte compares any models.

Pretrained Hub models (--model, e.g. google/gemma-3-270m) are scored the same way, except that the context
starts with the model's own BOS token when it has one (Gemma is trained with <bos> first; our GPT-2 runs with
EOS), and the window is capped at --max-context tokens. Results go to
checkpoints/hub_models/<model name>/wiki_sib200_eval/. Gated models (Gemma) need HF_TOKEN.

Human-annotated documents (--datasets annotated; --annotated-table, default the 7-language
data/rater_dataset_7languages/document_table.csv, ~970 documents/language, none of them in the LoRA training pool
data/pilot_corpus_7languages): every document is scored once, as above, and reported twice -- "annotated" over all
documents and "annotated_hq" over the high-quality part only (--datasets annotated_hq scores only that part), the top --hq-fraction (default 50%) of each language by
the human --hq-by score (default avg5, the mean of the 5 dimensions; score_annotated_dataset.select_high_quality).
Several --hq-by scores give one high-quality result each, e.g. --hq-by avg5 cleanliness -> annotated_hq and
annotated_hq_cleanliness (cleanliness is skewed to the top scores: its 50% cutoff splits a tie by doc_id).
Per-document rows go to <out-dir>/annotated/<language>.csv, topic = high_quality / other.

Bloom Library storybooks (--datasets bloom; sil-ai/bloom-lm, every book of the train, val and test files pooled,
one document per book): the languages it has -- Burmese 38 books, Filipino 68, Indonesian 259, Khmer 35, Thai 285,
Vietnamese 1; no Malay, so that language is skipped and the macro averages cover 6 languages, not 7. Simple
children's-story text, unlike Wikipedia; Vietnamese (one book) and Khmer (~12K characters) are too small for a
reliable number. The three JSON files are downloaded once to <--wikipedia-cache-dir>/bloom_lm/ (--prepare-only does
it too), so GPU jobs run offline. Per-book rows go to <out-dir>/bloom/<language>.csv, original_split = the file the
book came from.

Clean, human-translated text (all downloaded once to <--wikipedia-cache-dir>/<dataset>/, also by --prepare-only):
  bible  eBible corpus (github.com/BibleNLP/ebible), one open translation per language, the WHOLE text, one document
         per chapter (verses in order): Burmese Common Language Bible, Tagalog Bible (unfoldingWord), Indonesian AYT,
         Contextualized Malay NT (New Testament only), Thai KJV, Vietnamese 1923. No open Khmer translation: skipped.
  ntrex  NTREX-128 (github.com/MicrosoftTranslator/NTREX), professional translations of the WMT19 English news test
         set, the WHOLE set: 123 news articles per language (1,997 sentences), one document per article
         (DOCUMENT_IDS.tsv), sentences in order.
  alt    Asian Language Treebank (mutiyama/alt, alt-parallel), professional translations of English Wikinews:
         --alt-articles (default 1,000) of its 1,888 articles, drawn once with --seed among the articles complete in
         all 7 languages -- the SAME articles in every language -- one document per article, sentences in order.
  flores_wikibooks / flores_wikivoyage
         FLORES+ (openlanguagedata/flores_plus, gated: accept its terms; HF_TOKEN), professional translations of English
         Wikibooks (non-fiction books, Wikijunior) / Wikivoyage (travel guides) passages, dev + devtest pooled, one
         document per source page (its sentences in order): ~179 / ~176 pages, ~650 / ~670 sentences per language.
         Note: SIB-200 and Belebele are built on FLORES sentences, so these are not independent of those benchmarks.
Sentences and verses are joined with newlines. Per-document rows go to <out-dir>/<dataset>/<language>.csv.

The Wikipedia sample is drawn once and saved under --wikipedia-cache-dir (default data/eval_sets/, one JSONL per
language, named after the seed, sample size and --pilot-corpus-dir), so every model scores the same articles and GPU
jobs run offline; draw it on the login node first with --prepare-only. For the 7-language LoRA runs see
sh/pipelines/submit_ppl_7languages.sh (--pilot-corpus-dir data/pilot_corpus_7languages).

Run from the project root (GPU recommended; Wikipedia download is ~1.85GB total across the 6
languages, cached under --cache-dir after the first run). Requires torch, transformers,
huggingface_hub, pyarrow, pandas:
    python -m src.train_gpt2_from_scratch.eval_wiki_sib200 --run-dir checkpoints/gpt2_top_doc/random_20M_ep1_seed42
    python -m src.train_gpt2_from_scratch.eval_wiki_sib200 --run-dir checkpoints/gpt2_top_doc/random_20M_ep1_seed42 \\
        checkpoints/gpt2_top_doc/edu_20M_ep1_seed42 checkpoints/gpt2_top_doc/avg4_20M_ep1_seed42 \\
        checkpoints/gpt2_top_doc/avg5_20M_ep1_seed42 --comparison-file checkpoints/gpt2_top_doc/wiki_sib200_comparison.md
    python -m src.train_gpt2_from_scratch.eval_wiki_sib200 --run-dir checkpoints/gpt2_top_doc/random_20M_ep1_seed42 \
        --model google/gemma-3-270m --comparison-file checkpoints/hub_models/wiki_sib200_comparison.md
"""

import argparse
import csv
import json
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

PROGRESS = True
WIKIPEDIA_REVISION = "20231101"
SIB200_SPLITS = ["train", "dev", "test"]


def progress(iterable, **kwargs):
    if not PROGRESS:
        return iterable
    from tqdm import tqdm
    return tqdm(iterable, **kwargs)


WIKIPEDIA_LANGUAGES = {"fil": "tl", "indo": "id", "khmer": "km", "malay": "ms", "thai": "th", "vie": "vi",
                       "burmese": "my"}
BLOOM_LANGUAGES = {"burmese": "mya", "fil": "fil", "indo": "ind", "khmer": "khm", "thai": "tha", "vie": "vie"}  # no Malay
BLOOM_SPLITS = ("train", "val", "test")
EBIBLE_RAW = "https://raw.githubusercontent.com/BibleNLP/ebible/main/"
BIBLE_TRANSLATIONS = {"burmese": "mya-mya", "fil": "tgl-tglulb", "indo": "ind-indayt", "malay": "zlm-zlmKSZI",
                      "thai": "tha-thaKJV", "vie": "vie-vie1934"}  # no open Khmer translation
NTREX_RAW = "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/main/"
NTREX_FILES = {"burmese": "mya", "fil": "fil", "indo": "ind", "khmer": "khm", "malay": "msa", "thai": "tha", "vie": "vie"}
FLORES_CODES = {"burmese": "mya_Mymr", "fil": "fil_Latn", "indo": "ind_Latn", "khmer": "khm_Khmr", "malay": "zsm_Latn",
                "thai": "tha_Thai", "vie": "vie_Latn"}
ALT_CODES = {"burmese": "my", "fil": "fil", "indo": "id", "khmer": "khm", "malay": "ms", "thai": "th", "vie": "vi"}
SIB200_LANGUAGES = {"fil": "tgl_Latn", "indo": "ind_Latn", "khmer": "khm_Khmr",
                    "malay": "zsm_Latn", "thai": "tha_Thai", "vie": "vie_Latn", "burmese": "mya_Mymr"}


# --------------------------------------------------------------------------
# Wikipedia: load, clean, dedup, sample
# --------------------------------------------------------------------------

def text_hash(text: str) -> str:
    """Identical to extract_corpus.py's text_hash -- same rule, so hashes from
    data/pilot_corpus/<language>.csv directly compare against Wikipedia article text."""
    import hashlib
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def is_eligible_wikipedia_article(text: str, min_chars: int = 200) -> bool:
    """Protocol section 2's cleaning criteria, made concrete and documented here since the
    protocol only gives examples ("such as"), not an exact algorithm:
      - reject empty or near-empty text (fewer than `min_chars` characters after stripping)
      - reject text containing raw HTML tags (<div, <table, <span -- signs of corrupted
        extraction, e.g. this dump's "Main Page" entries that weren't stripped of templates)
      - reject text that is almost entirely short lines (a navigation/list page: >= 8 non-empty
        lines and an average line length under 25 characters, vs. ordinary prose paragraphs)
    """
    stripped = text.strip()
    if len(stripped) < min_chars:
        return False
    if re.search(r"<(div|table|span)[\s>]", stripped, re.IGNORECASE):
        return False
    lines = [l for l in stripped.split("\n") if l.strip()]
    if len(lines) >= 8 and statistics.mean(len(l) for l in lines) < 25:
        return False
    return True


def load_pilot_corpus_hashes(language: str, pilot_corpus_dir: Path) -> set[str]:
    import pandas as pd
    path = pilot_corpus_dir / f"{language}.csv"
    if not path.is_file():
        print(f"Note: {path} not found, skipping the training-overlap exclusion for {language}", flush=True)
        return set()
    return set(pd.read_csv(path, usecols=["text_hash"])["text_hash"])


def wikipedia_sample_path(cache_dir: Path, language: str, seed: int, num_samples: int, pilot_corpus_dir: Path,
                          min_chars: int) -> Path:
    return cache_dir / (f"wikipedia_{WIKIPEDIA_LANGUAGES[language]}_{WIKIPEDIA_REVISION}_n{num_samples}_seed{seed}_"
                        f"min{min_chars}_excl-{pilot_corpus_dir.name}.jsonl")


def load_wikipedia(language: str, seed: int, num_samples: int, pilot_corpus_dir: Path,
                   min_chars: int, cache_dir: Path | None = None) -> list[dict]:
    """The sampled articles; with `cache_dir`, read from / written to a JSONL file there, so the sample is drawn once
    (on a node with network: the Hub file listing needs it) and every later model scores exactly these articles."""
    path = wikipedia_sample_path(cache_dir, language, seed, num_samples, pilot_corpus_dir, min_chars) \
        if cache_dir else None
    if path and path.is_file():
        with path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f]
    examples = sample_wikipedia(language, seed, num_samples, pilot_corpus_dir, min_chars)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(ex, ensure_ascii=False) + "\n" for ex in examples)
        print(f"  [wikipedia/{language}] wrote {len(examples)} sampled articles to {path}", flush=True)
    return examples


def sample_wikipedia(language: str, seed: int, num_samples: int, pilot_corpus_dir: Path,
                     min_chars: int) -> list[dict]:
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download

    code = WIKIPEDIA_LANGUAGES[language]
    config = f"{WIKIPEDIA_REVISION}.{code}"
    api = HfApi()
    files = sorted(f for f in api.list_repo_files("wikimedia/wikipedia", repo_type="dataset")
                  if f.startswith(f"{config}/"))
    frames = [pd.read_parquet(hf_hub_download("wikimedia/wikipedia", f, repo_type="dataset")) for f in files]
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]

    exclude = load_pilot_corpus_hashes(language, pilot_corpus_dir)
    eligible = []
    excluded_overlap = 0
    for row in df.itertuples(index=False):
        if not is_eligible_wikipedia_article(row.text, min_chars):
            continue
        h = text_hash(row.text)
        if h in exclude:
            excluded_overlap += 1
            continue
        eligible.append(row)
    if excluded_overlap:
        print(f"  [wikipedia/{language}] excluded {excluded_overlap} article(s) overlapping the pilot "
              f"training corpus", flush=True)

    rng = random.Random(f"{seed}:{language}")
    n = min(num_samples, len(eligible))
    if n < num_samples:
        print(f"  [wikipedia/{language}] only {len(eligible)} eligible articles, short of the requested "
              f"{num_samples}", flush=True)
    sampled = rng.sample(eligible, n)
    return [{"example_id": f"wiki-{code}-{r.id}", "language": language, "text": r.text,
             "original_split": "train", "topic": "", "source_url": r.url} for r in sampled]


# --------------------------------------------------------------------------
# SIB-200: load (all splits pooled, no sampling)
# --------------------------------------------------------------------------

def bloom_files(cache_dir: Path) -> dict[str, Path]:
    """The sil-ai/bloom-lm split files (JSON: language code -> list of books), downloaded once to cache_dir/bloom_lm/."""
    out = cache_dir / "bloom_lm"
    paths = {s: out / f"bloom_lm_{s}.json" for s in BLOOM_SPLITS}
    if not all(p.is_file() for p in paths.values()):
        from huggingface_hub import hf_hub_download
        for s, p in paths.items():
            hf_hub_download("sil-ai/bloom-lm", p.name, repo_type="dataset", local_dir=out)
    return paths


def load_bloom(language: str, cache_dir: Path) -> list[dict]:
    """Every book of one language, train + val + test pooled (empty for a language bloom-lm does not have)."""
    code = BLOOM_LANGUAGES.get(language)
    if code is None:
        return []
    examples = []
    for split, path in bloom_files(cache_dir).items():
        for i, book in enumerate(json.loads(path.read_text(encoding="utf-8")).get(code, [])):
            if book["text"].strip():
                examples.append({"language": language, "example_id": f"bloom-{code}-{split}-{i}-{book.get('bookInstanceId', '')}",
                                 "original_split": split, "topic": "", "source_url": "", "text": book["text"]})
    return examples


def fetch(url: str, path: Path) -> Path:
    """Download url to path once (later runs, and offline GPU jobs, read the saved copy)."""
    if not path.is_file():
        import urllib.request
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(urllib.request.urlopen(url, timeout=120).read())
        tmp.replace(path)
    return path


def doc_example(language: str, example_id: str, split: str, text: str, url: str = "") -> dict:
    return {"language": language, "example_id": example_id, "original_split": split, "topic": "", "source_url": url,
            "text": text}


def load_bible(language: str, cache_dir: Path) -> list[dict]:
    """The whole open eBible translation of a language, one document per chapter (verses in order)."""
    name = BIBLE_TRANSLATIONS.get(language)
    if name is None:
        return []
    vref = fetch(EBIBLE_RAW + "metadata/vref.txt", cache_dir / "bible" / "vref.txt").read_text(encoding="utf-8").splitlines()
    verses = fetch(EBIBLE_RAW + f"corpus/{name}.txt", cache_dir / "bible" / f"{name}.txt").read_text(encoding="utf-8").splitlines()
    chapters: dict[str, list[str]] = {}
    for ref, verse in zip(vref, verses):
        verse = verse.strip()
        if verse and verse != "<range>":  # <range>: the verse is merged into the previous line
            chapters.setdefault(ref.split(":")[0], []).append(verse)  # "GEN 1:1" -> "GEN 1"
    return [doc_example(language, f"{name}:{chapter}", "bible", "\n".join(vs)) for chapter, vs in chapters.items()]


def load_ntrex(language: str, cache_dir: Path) -> list[dict]:
    """All 123 NTREX-128 news articles of a language, one document per article (sentences in order)."""
    code = NTREX_FILES[language]
    doc_ids = fetch(NTREX_RAW + "DOCUMENT_IDS.tsv", cache_dir / "ntrex" / "DOCUMENT_IDS.tsv").read_text(encoding="utf-8").splitlines()
    lines = fetch(NTREX_RAW + f"NTREX-128/newstest2019-ref.{code}.txt",
                  cache_dir / "ntrex" / f"newstest2019-ref.{code}.txt").read_text(encoding="utf-8").splitlines()
    if len(lines) != len(doc_ids):
        raise SystemExit(f"NTREX {code}: {len(lines)} sentences but {len(doc_ids)} document ids")
    docs: dict[str, list[str]] = {}
    for doc_id, line in zip(doc_ids, lines):
        if line.strip():
            docs.setdefault(doc_id.strip(), []).append(line.strip())
    return [doc_example(language, f"ntrex:{d}", "test", "\n".join(ss)) for d, ss in docs.items()]


def load_alt(language: str, cache_dir: Path, n_articles: int, seed: int) -> list[dict]:
    """--alt-articles ALT articles (the same ones for every language), one document per article."""
    import pyarrow.parquet as pq
    out = cache_dir / "alt"
    rows = []
    for split in ("train", "validation", "test"):
        path = out / f"alt-parallel-{split}.parquet"
        if not path.is_file():
            from huggingface_hub import hf_hub_download
            out.mkdir(parents=True, exist_ok=True)
            Path(hf_hub_download("mutiyama/alt", f"alt-parallel/{split}-00000-of-00001.parquet", repo_type="dataset",
                                 local_dir=out / "hub")).replace(path)
        rows += [{**r, "split": split} for r in pq.read_table(path).to_pylist()]
    articles: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        articles[r["SNT.URLID"]].append(r)
    complete = sorted(a for a, rs in articles.items()
                      if all(all(((r["translation"] or {}).get(c) or "").strip() for r in rs) for c in ALT_CODES.values()))
    natural = lambda x: [int(p) if p.isdigit() else p for p in re.split(r"[-.]", x)]  # "4735-2": a split sentence
    chosen = sorted(random.Random(f"alt:{seed}").sample(complete, min(n_articles, len(complete))), key=natural)
    code = ALT_CODES[language]
    docs = []
    for a in chosen:
        rs = sorted(articles[a], key=lambda r: natural(r["SNT.URLID.SNTID"]))
        docs.append(doc_example(language, f"alt:{a}", rs[0]["split"], "\n".join(r["translation"][code].strip() for r in rs),
                                rs[0].get("url") or ""))
    return docs


def load_flores(language: str, cache_dir: Path, domain: str) -> list[dict]:
    """FLORES+ dev + devtest sentences of one source domain (wikibooks, wikivoyage), one document per source page."""
    from huggingface_hub import hf_hub_download
    code = FLORES_CODES[language]
    pages: dict[tuple, list[dict]] = {}
    for split in ("dev", "devtest"):
        path = cache_dir / "flores_plus" / split / f"{code}.jsonl"
        if not path.is_file():
            hf_hub_download("openlanguagedata/flores_plus", f"{split}/{code}.jsonl", repo_type="dataset",
                            local_dir=cache_dir / "flores_plus")
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["domain"] == domain:
                pages.setdefault((split, r["url"]), []).append(r)
    return [doc_example(language, f"flores:{split}:{rs[0]['id']}", split,
                        "\n".join(r["text"].strip() for r in sorted(rs, key=lambda r: r["id"])), url)
            for (split, url), rs in pages.items()]


def load_sib200_text(language: str) -> list[dict]:
    from huggingface_hub import hf_hub_download

    code = SIB200_LANGUAGES[language]
    out = []
    for split in SIB200_SPLITS:
        path = hf_hub_download("Davlan/sib200", f"data/{code}/{split}.tsv", repo_type="dataset")
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                out.append({"example_id": f"sib200-{code}-{row['index_id']}", "language": language,
                           "text": row["text"], "original_split": split, "topic": row["category"],
                           "source_url": ""})
    return out


# --------------------------------------------------------------------------
# Human-annotated SEA-Rater documents: all, and the high-quality part by the human scores
# --------------------------------------------------------------------------

def hq_dataset(hq_by: str) -> str:
    """Result name of one high-quality definition: annotated_hq for avg5 (the original one), else annotated_hq_<by>."""
    return "annotated_hq" if hq_by == "avg5" else f"annotated_hq_{hq_by}"


def load_annotated(table: Path, languages: list[str], hq_by: list[str], hq_fraction: float) -> list[dict]:
    """Every document of the annotated table in `languages`. `high_quality` lists the `hq_by` scores for which the
    document is in the top `hq_fraction` of its language (score_annotated_dataset.select_high_quality: ties at the
    cutoff broken by doc_id, documents missing that score never high quality); `topic` is the same list joined with
    "+" ("other" if empty), for the per-document CSVs."""
    from src.train_gpt2_from_scratch.score_annotated_dataset import (compute_importance_scores, load_table,
                                                                     select_high_quality)
    rows = [r for r in load_table(table) if r["language"] in languages]
    scores = compute_importance_scores(rows)
    kept = {}
    for by in hq_by:
        per_language, _ = select_high_quality(scores, hq_fraction, by)
        kept[by] = set().union(*per_language.values()) if per_language else set()
    out = []
    for r in rows:
        member = [by for by in hq_by if r["doc_id"] in kept[by]]
        out.append({"example_id": r["doc_id"], "language": r["language"], "text": r["text"], "original_split": "",
                    "topic": "+".join(f"high_quality_{by}" for by in member) or "other", "source_url": "",
                    "high_quality": member})
    return out


def run_annotated(model, tokenizer, model_id: str, training_seed, languages: list[str], table: Path,
                  hq_by: list[str], hq_fraction: float, device, use_bf16: bool, seq_len: int, stride: int,
                  max_chars: int, out_dir: Path, start_id: int | None = None, hq_only: bool = False) -> list[dict]:
    """One scoring pass, one result per document set: "annotated" (every document) and one hq_dataset(by) per
    `hq_by` score (its top `hq_fraction` per language); with `hq_only`, only documents in at least one high-quality
    set are scored and "annotated" is left out."""
    examples = load_annotated(table, languages, hq_by, hq_fraction)
    if hq_only:
        examples = [e for e in examples if e["high_quality"]]
    sets = ([] if hq_only else [("annotated", "all", lambda r: True)]) + \
        [(hq_dataset(by), f"top {hq_fraction:.0%} by {by}", lambda r, by=by: by in r["high_quality"]) for by in hq_by]
    per_set = {dataset: {} for dataset, _, _ in sets}
    for language in languages:
        records = []
        for ex in progress([e for e in examples if e["language"] == language], desc=f"annotated/{language}",
                           unit="doc"):
            nll, n = score_document(model, tokenizer, ex["text"], device, use_bf16, seq_len, stride, max_chars,
                                    start_id)
            records.append({**ex, "nll_sum": nll, "valid_target_tokens": n,
                            "text_bytes": len(ex["text"][:max_chars].encode("utf-8"))})
        if not records:
            continue
        write_predictions(out_dir / "annotated" / f"{language}.csv", model_id, training_seed, "sea-rater-annotated",
                          table.parent.name, records)
        for dataset, label, member in sets:
            g = per_set[dataset][language] = group_loss([r for r in records if member(r)])
            print(f"  [annotated/{language}, {label}] documents={g['n_documents']} loss={g['loss']:.4f} "
                  f"perplexity={g['perplexity']:.1f} bits/byte={g['bits_per_byte']:.4f}", flush=True)
    results = []
    for (dataset, _, _), by in zip(sets, ([] if hq_only else [None]) + list(hq_by)):
        per_language = per_set[dataset]
        results.append({"dataset": dataset, "per_language": per_language,
                        "macro_loss": statistics.mean(v["loss"] for v in per_language.values()),
                        "macro_bits_per_byte": statistics.mean(v["bits_per_byte"] for v in per_language.values()),
                        **({"high_quality": {"by": by, "fraction": hq_fraction}} if by else {})})
    return results


# --------------------------------------------------------------------------
# Scoring: sliding window so every content token is scored exactly once
# --------------------------------------------------------------------------

def _autocast(device, use_bf16):
    if use_bf16 and torch.device(device).type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cpu", enabled=False)


@torch.no_grad()
def score_document(model, tokenizer, text: str, device, use_bf16: bool, seq_len: int, stride: int,
                   max_chars: int, start_id: int | None = None) -> tuple[float, int]:
    """Summed negative log-likelihood and valid-target-token count for `text`, with one EOS
    prepended as context (matching training) and a sliding window over long content so nothing is
    truncated: each window after the first only scores the tokens beyond what the previous window
    already scored, using the rest purely as context (protocol section 4's "count each scored
    target token once; exclude overlap used only as context"). Returns (nll_sum, valid_tokens)."""
    eos_id = tokenizer.eos_token_id if start_id is None else start_id
    content_ids = tokenizer(text[:max_chars], add_special_tokens=False)["input_ids"]
    ids = [eos_id] + content_ids
    total = len(ids)

    total_nll, total_count, scored_until, begin = 0.0, 0, 0, 0
    while True:
        end = min(begin + seq_len, total)
        window = ids[begin:end]
        input_ids = torch.tensor([window], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)
        with _autocast(device, use_bf16):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        # targets are the window positions after what the previous window already scored (abs > scored_until),
        # each predicted from the position before it
        first = max(1, scored_until - begin + 1)
        if first < len(window):
            total_nll += F.cross_entropy(logits[0, first - 1:-1].float(), input_ids[0, first:],
                                         reduction="sum").item()
            total_count += len(window) - first
        scored_until = end - 1
        if end == total:
            break
        begin += stride
    return total_nll, total_count


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def write_predictions(path: Path, model_id: str, training_seed, dataset: str, dataset_revision: str,
                      records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model_id", "training_seed", "dataset", "dataset_revision", "language", "example_id",
                         "original_split", "topic", "source_url", "nll_sum", "valid_target_tokens", "text_bytes"])
        for r in records:
            writer.writerow([model_id, training_seed, dataset, dataset_revision, r["language"], r["example_id"],
                            r["original_split"], r["topic"], r["source_url"],
                            f"{r['nll_sum']:.6f}", r["valid_target_tokens"], r.get("text_bytes", "")])


def group_loss(records: list[dict]) -> dict:
    """L_G = sum(S_d) / sum(N_d); never average per-document perplexities (protocol section 4)."""
    s = sum(r["nll_sum"] for r in records)
    n = sum(r["valid_target_tokens"] for r in records)
    n_bytes = sum(r.get("text_bytes", 0) for r in records)
    loss = s / n if n else float("nan")
    return {"n_documents": len(records), "valid_target_tokens": n, "loss": loss,
           "perplexity": math.exp(loss) if n else float("nan"), "text_bytes": n_bytes,
           "bits_per_byte": s / math.log(2) / n_bytes if n_bytes else float("nan")}


NORMALIZE_TEXT = False   # --normalize-text: held-out text normalized like the training data (paper, Appendix C)
_ZAWGYI_FIX = None


def normalize_text(dataset: str, language: str, text: str) -> str:
    """With --normalize-text, normalize a held-out text like the training data (paper, Appendix C): remove zero-width
    spaces (U+200B; the FineWeb2 training pool has none, while e.g. Khmer Wikipedia has ~34 per 1,000 characters) and
    convert NTREX-128 Burmese, which is Zawgyi-encoded, to Unicode with the same conversion as the training pool
    (encode.fix_row). Without the flag, the text is returned unchanged."""
    global _ZAWGYI_FIX
    if not NORMALIZE_TEXT:
        return text
    if dataset == "ntrex" and language == "burmese":
        if _ZAWGYI_FIX is None:
            from myanmartools import ZawgyiDetector
            try:
                from .encode import fix_row
            except ImportError:
                from encode import fix_row
            detector = ZawgyiDetector()
            _ZAWGYI_FIX = lambda t: fix_row(t, detector)  # noqa: E731
        text = _ZAWGYI_FIX(text)
    return text.replace("​", "")


def normalized(dataset: str, language: str, examples: list[dict]) -> list[dict]:
    return [{**ex, "text": normalize_text(dataset, language, ex["text"])} for ex in examples]


def run_wikipedia(model, tokenizer, model_id: str, training_seed, languages: list[str], seed: int,
                  num_samples: int, pilot_corpus_dir: Path, min_chars: int, device, use_bf16: bool,
                  seq_len: int, stride: int, max_chars: int, out_dir: Path, start_id: int | None = None,
                  cache_dir: Path | None = None) -> dict:
    per_language = {}
    for language in languages:
        examples = normalized("wikipedia", language,
                              load_wikipedia(language, seed, num_samples, pilot_corpus_dir, min_chars, cache_dir))
        records = []
        for ex in progress(examples, desc=f"wikipedia/{language}", unit="doc"):
            nll, n = score_document(model, tokenizer, ex["text"], device, use_bf16, seq_len, stride, max_chars,
                                    start_id)
            records.append({**ex, "nll_sum": nll, "valid_target_tokens": n,
                            "text_bytes": len(ex["text"][:max_chars].encode("utf-8"))})
        write_predictions(out_dir / "wikipedia" / f"{language}.csv", model_id, training_seed, "wikimedia/wikipedia",
                          WIKIPEDIA_REVISION, records)
        per_language[language] = group_loss(records)
        g = per_language[language]
        print(f"  [wikipedia/{language}] articles={g['n_documents']} loss={g['loss']:.4f} "
              f"perplexity={g['perplexity']:.1f} bits/byte={g['bits_per_byte']:.4f}", flush=True)
    macro = statistics.mean(v["loss"] for v in per_language.values()) if per_language else float("nan")
    macro_bpb = statistics.mean(v["bits_per_byte"] for v in per_language.values()) if per_language else float("nan")
    return {"dataset": "wikipedia", "per_language": per_language, "macro_loss": macro, "macro_bits_per_byte": macro_bpb}


DOCUMENT_SOURCES = {"bloom": ("sil-ai/bloom-lm", "main", "book"), "bible": ("BibleNLP/ebible", "main", "chapter"),
                    "ntrex": ("MicrosoftTranslator/NTREX", "NTREX-128", "article"), "alt": ("mutiyama/alt", "alt-parallel", "article"),
                    "flores_wikibooks": ("openlanguagedata/flores_plus", "dev+devtest", "page"),
                    "flores_wikivoyage": ("openlanguagedata/flores_plus", "dev+devtest", "page")}


def run_documents(dataset: str, examples_of, model, tokenizer, model_id: str, training_seed, languages: list[str], device,
                  use_bf16: bool, seq_len: int, stride: int, max_chars: int, out_dir: Path,
                  start_id: int | None = None) -> dict:
    """Score every document examples_of(language) returns (bloom, bible, ntrex, alt), exactly as Wikipedia articles;
    a language without documents is skipped (and left out of the macro averages)."""
    source, revision, unit = DOCUMENT_SOURCES[dataset]
    per_language = {}
    for language in languages:
        examples = normalized(dataset, language, examples_of(language))
        if not examples:
            print(f"  [{dataset}/{language}] not in {source}, skipped", flush=True)
            continue
        records = []
        for ex in progress(examples, desc=f"{dataset}/{language}", unit=unit):
            nll, n = score_document(model, tokenizer, ex["text"], device, use_bf16, seq_len, stride, max_chars, start_id)
            records.append({**ex, "nll_sum": nll, "valid_target_tokens": n,
                            "text_bytes": len(ex["text"][:max_chars].encode("utf-8"))})
        write_predictions(out_dir / dataset / f"{language}.csv", model_id, training_seed, source, revision, records)
        per_language[language] = group_loss(records)
        g = per_language[language]
        print(f"  [{dataset}/{language}] {unit}s={g['n_documents']} loss={g['loss']:.4f} "
              f"perplexity={g['perplexity']:.1f} bits/byte={g['bits_per_byte']:.4f}", flush=True)
    macro = statistics.mean(v["loss"] for v in per_language.values()) if per_language else float("nan")
    macro_bpb = statistics.mean(v["bits_per_byte"] for v in per_language.values()) if per_language else float("nan")
    return {"dataset": dataset, "per_language": per_language, "macro_loss": macro, "macro_bits_per_byte": macro_bpb}


def run_sib200(model, tokenizer, model_id: str, training_seed, languages: list[str], device, use_bf16: bool,
              seq_len: int, stride: int, out_dir: Path, start_id: int | None = None) -> dict:
    per_language = {}
    for language in languages:
        examples = load_sib200_text(language)
        records = []
        for ex in progress(examples, desc=f"sib200/{language}", unit="sent"):
            nll, n = score_document(model, tokenizer, ex["text"], device, use_bf16, seq_len, stride, max_chars=10 ** 9,
                                    start_id=start_id)
            records.append({**ex, "nll_sum": nll, "valid_target_tokens": n, "text_bytes": len(ex["text"].encode("utf-8"))})
        write_predictions(out_dir / "sib200" / f"{language}.csv", model_id, training_seed, "Davlan/sib200",
                          "main", records)
        by_topic = defaultdict(list)
        for r in records:
            by_topic[r["topic"]].append(r)
        per_language[language] = {"pooled": group_loss(records),
                                  "by_topic": {t: group_loss(rs) for t, rs in by_topic.items()}}
        g = per_language[language]["pooled"]
        print(f"  [sib200/{language}] sentences={g['n_documents']} loss={g['loss']:.4f} "
              f"perplexity={g['perplexity']:.1f} bits/byte={g['bits_per_byte']:.4f}", flush=True)
    macro = statistics.mean(v["pooled"]["loss"] for v in per_language.values()) if per_language else float("nan")
    macro_bpb = (statistics.mean(v["pooled"]["bits_per_byte"] for v in per_language.values()) if per_language
                 else float("nan"))
    return {"dataset": "sib200", "per_language": per_language, "macro_loss": macro, "macro_bits_per_byte": macro_bpb}


def add_loss_diff(results: list[dict], baseline: list[dict] | None) -> None:
    """In place: adds loss_diff_vs_random to every per-language (and sib200 by_topic) entry."""
    if baseline is None:
        return
    base_by_dataset = {b["dataset"]: b for b in baseline}
    for r in results:
        b = base_by_dataset.get(r["dataset"])
        if b is None:
            continue
        for language, v in r["per_language"].items():
            bv = b["per_language"].get(language)
            if bv is None:
                continue
            if r["dataset"] == "sib200":
                v["pooled"]["loss_diff_vs_random"] = v["pooled"]["loss"] - bv["pooled"]["loss"]
                for topic, tv in v["by_topic"].items():
                    btv = bv["by_topic"].get(topic)
                    if btv is not None:
                        tv["loss_diff_vs_random"] = tv["loss"] - btv["loss"]
            else:
                v["loss_diff_vs_random"] = v["loss"] - bv["loss"]


DATASET_TITLES = {
    "wikipedia": lambda r: "Wikipedia",
    "sib200": lambda r: "SIB-200 (pooled per language)",
    "annotated": lambda r: "Human-annotated documents (all)",
    "bloom": lambda r: f"Bloom Library storybooks (sil-ai/bloom-lm, all splits; {len(r['per_language'])} languages, no Malay)",
    "bible": lambda r: f"Bible (eBible, whole text, one document per chapter; {len(r['per_language'])} languages, no Khmer)",
    "ntrex": lambda r: "NTREX-128 news (all 123 articles per language)",
    "flores_wikibooks": lambda r: "FLORES+ Wikibooks passages (dev+devtest, one document per source page)",
    "flores_wikivoyage": lambda r: "FLORES+ Wikivoyage passages (dev+devtest, one document per source page)",
    "alt": lambda r: f"ALT news (the same {next(iter(r['per_language'].values()))['n_documents']:,} articles per language)",
}


def dataset_title(r: dict) -> str:
    if r["dataset"].startswith("annotated_hq"):
        hq = r["high_quality"]
        return (f"Human-annotated documents, high quality (top {hq['fraction']:.0%} per language by human {hq['by']}"
                + ("; most documents share the top scores, so the cutoff splits a tie by doc_id" if hq["by"] in
                   ("cleanliness",) else "") + ")")
    return DATASET_TITLES[r["dataset"]](r)


def write_summary(path: Path, results: list[dict]) -> None:
    lines = ["# Perplexity evaluation summary (Wikipedia / SIB-200 / human-annotated documents)", ""]
    for r in results:
        if r["dataset"] != "sib200":
            lines += [f"## {dataset_title(r)}", "",
                     "| Language | Documents | Valid target tokens | Loss | PPL | Bits/byte | Loss vs. baseline |",
                     "| --- | --- | --- | --- | --- | --- | --- |"]
            for lang, v in r["per_language"].items():
                diff = v.get("loss_diff_vs_random")
                lines.append(f"| {lang} | {v['n_documents']} | {v['valid_target_tokens']:,} | {v['loss']:.4f} | "
                            f"{v['perplexity']:.1f} | {v.get('bits_per_byte', float('nan')):.4f} | "
                            f"{'' if diff is None else f'{diff:+.4f}'} |")
        else:
            lines += ["## SIB-200 (pooled per language)", "",
                     "| Language | Sentences | Valid target tokens | Loss | PPL | Bits/byte | Loss vs. baseline |",
                     "| --- | --- | --- | --- | --- | --- | --- |"]
            for lang, v in r["per_language"].items():
                p = v["pooled"]
                diff = p.get("loss_diff_vs_random")
                lines.append(f"| {lang} | {p['n_documents']} | {p['valid_target_tokens']:,} | {p['loss']:.4f} | "
                            f"{p['perplexity']:.1f} | {p.get('bits_per_byte', float('nan')):.4f} | "
                            f"{'' if diff is None else f'{diff:+.4f}'} |")
            lines += ["", "### SIB-200 by topic", "",
                     "| Language | Topic | Sentences | Loss | PPL |", "| --- | --- | --- | --- | --- |"]
            for lang, v in r["per_language"].items():
                for topic, tv in sorted(v["by_topic"].items()):
                    lines.append(f"| {lang} | {topic} | {tv['n_documents']} | {tv['loss']:.4f} | {tv['perplexity']:.1f} |")
        lines += [f"| **macro** | | | **{r['macro_loss']:.4f}** | | **{r.get('macro_bits_per_byte', float('nan')):.4f}** | |", ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_comparison(path: Path, run_names: list[str], all_results: dict[str, list[dict]]) -> None:
    lines = ["# Perplexity evaluation: run comparison", "", f"Baseline: `{run_names[0]}`", "",
             "Loss and PPL are per token: compare them only between models with the same tokenizer. Bits per byte "
             "(lower is better) compares any models, e.g. our GPT-2 runs against a pretrained model.", ""]
    metrics = [("loss", "loss", "{:.4f}", "macro_loss"), ("perplexity", "PPL", "{:.1f}", None),
               ("bits_per_byte", "bits per byte", "{:.4f}", "macro_bits_per_byte")]
    for dataset in dict.fromkeys(x["dataset"] for name in run_names for x in all_results[name]):
        found = [x for name in run_names for x in all_results[name] if x["dataset"] == dataset]
        if not found:
            continue
        languages = sorted({l for x in found for l in x["per_language"]})
        for key, label, fmt, macro_key in metrics:
            lines += [f"## {dataset_title(found[0])}: {label}", "",
                      "| Run | " + " | ".join(languages) + " | macro |",
                      "| --- |" + " --- |" * (len(languages) + 1)]
            for name in run_names:
                r = next((x for x in all_results[name] if x["dataset"] == dataset), None)
                if r is None:
                    continue
                cells, values = [], []
                for l in languages:
                    v = r["per_language"].get(l)
                    if v is None:
                        cells.append("N/A")
                    else:
                        value = (v["pooled"] if dataset == "sib200" else v).get(key, float("nan"))
                        values.append(value)
                        cells.append(fmt.format(value))
                macro = r.get(macro_key, float("nan")) if macro_key else math.exp(r["macro_loss"])
                lines.append(f"| {name} | " + " | ".join(cells) + f" | {fmt.format(macro)} |")
            lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def unique_names(entries: list[tuple]) -> list[tuple]:
    """Entries whose display names collide (e.g. the GPT-2 random_20M run and a LoRA random_20M run, or several
    merged models all called 'final') get the folder above prefixed, so comparison tables keep every row."""
    names = [e[0] for e in entries]
    out = []
    for e in entries:
        name = e[0]
        if names.count(name) > 1:
            src = Path(str(e[2]))
            run = src.parent if src.name == "final" else src
            name = f"{run.parent.name}/{run.name}"
        out.append((name,) + tuple(e[1:]))
    return out

def training_seed_of(run_dir: Path) -> str:
    m = re.search(r"seed(\d+)$", run_dir.name)
    return m.group(1) if m else "unknown"


def document_loaders(args) -> dict:
    cache = args.wikipedia_cache_dir
    return {"bloom": lambda l: load_bloom(l, cache), "bible": lambda l: load_bible(l, cache),
            "ntrex": lambda l: load_ntrex(l, cache), "alt": lambda l: load_alt(l, cache, args.alt_articles, args.seed),
            "flores_wikibooks": lambda l: load_flores(l, cache, "wikibooks"),
            "flores_wikivoyage": lambda l: load_flores(l, cache, "wikivoyage")}


def main():
    global PROGRESS, NORMALIZE_TEXT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, nargs="+", default=[],
                        help="GPT-2 pilot run folders; the first entry (run dir, else model) is the baseline for loss_diff")
    parser.add_argument("--model", nargs="+", default=[],
                        help="Pretrained causal LMs: Hugging Face Hub IDs or local model folders, e.g. google/gemma-3-270m")
    parser.add_argument("--max-context", type=int, default=2048, help="--model only: context window cap")
    parser.add_argument("--datasets", nargs="+", default=["wikipedia", "sib200"],
                        choices=["wikipedia", "sib200", "annotated", "annotated_hq", "bloom", "bible", "ntrex", "alt",
                                 "flores_wikibooks", "flores_wikivoyage"],
                        help="annotated = the human-annotated documents (--annotated-table), reported for all of them "
                             "and for the high-quality part; annotated_hq = only the high-quality part is scored")
    parser.add_argument("--languages", nargs="+", default=None, help="Default: all 7 project languages")
    parser.add_argument("--num-samples", type=int, default=1000, help="Wikipedia articles per language")
    parser.add_argument("--alt-articles", type=int, default=1000, help="ALT articles (the same ones in every language)")
    parser.add_argument("--min-chars", type=int, default=200, help="Wikipedia eligibility threshold")
    parser.add_argument("--max-article-chars", type=int, default=50_000,
                        help="Truncate pathologically long Wikipedia articles before scoring (bounds worst-case "
                             "runtime; well above the typical article length)")
    parser.add_argument("--stride", type=int, default=None, help="Sliding-window stride; default seq_len // 2")
    parser.add_argument("--pilot-corpus-dir", type=Path, default=Path("data/pilot_corpus"),
                        help="Used for the Wikipedia/training-overlap exclusion check")
    parser.add_argument("--wikipedia-cache-dir", type=Path, default=Path("data/eval_sets"),
                        help="Sampled Wikipedia articles are saved here (JSONL) and reused by every later run")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Only sample and save the Wikipedia articles (login node, needs network); no model")
    parser.add_argument("--annotated-table", type=Path, default=Path("data/rater_dataset_7languages/document_table.csv"))
    parser.add_argument("--hq-by", nargs="+", default=["avg5"], choices=["edu", "avg4", "avg5", "educational_value", "reasoning",
                                                            "professionalism", "cleanliness", "cultural_nuances"],
                        help="Human score(s) defining high-quality annotated documents; one result per score "
                             "(annotated_hq for avg5, annotated_hq_<score> otherwise), e.g. --hq-by avg5 cleanliness")
    parser.add_argument("--hq-fraction", type=float, default=0.5, help="Top fraction per language that is high quality")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=None, help="Default: <run-dir>/<--out-name>")
    parser.add_argument("--out-name", default="wiki_sib200_eval",
                        help="Per-model output folder name, e.g. to keep a Wikipedia-only run apart from another one")
    parser.add_argument("--comparison-file", type=Path, default=None)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--normalize-text", action="store_true",
                        help="Normalize held-out text like the training data (paper, Appendix C): remove zero-width "
                             "spaces everywhere and convert NTREX Burmese from Zawgyi to Unicode (encode.fix_row)")
    args = parser.parse_args()

    NORMALIZE_TEXT = args.normalize_text
    PROGRESS = not args.no_progress
    use_bf16 = not args.no_bf16
    languages = args.languages or list(WIKIPEDIA_LANGUAGES)
    if args.prepare_only:
        for language in languages:
            examples = load_wikipedia(language, args.seed, args.num_samples, args.pilot_corpus_dir, args.min_chars,
                                      args.wikipedia_cache_dir)
            print(f"  [wikipedia/{language}] {len(examples)} articles ready", flush=True)
        for dataset, examples_of in document_loaders(args).items():
            if dataset in args.datasets:
                for language in languages:
                    print(f"  [{dataset}/{language}] {len(examples_of(language))} documents ready", flush=True)
        return
    if not args.run_dir and not args.model:
        parser.error("give at least one --run-dir or --model")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # (name, tokenizer source, model source, default output dir, training seed, is a pretrained Hub/local model)
    entries = [(d.name, d / "tokenizer", d / "final", d / args.out_name, training_seed_of(d), False)
               for d in args.run_dir]
    for m in args.model:
        local = Path(m)
        if local.name == "final":  # a LoRA run's merged model: name and outputs follow the run
            entries.append((local.parent.name, m, m, local.parent / args.out_name, training_seed_of(local.parent), True))
        else:
            short = m.rstrip("/").split("/")[-1]
            entries.append((short, m, m, Path("checkpoints/hub_models") / short / args.out_name, "pretrained", True))
    entries = unique_names(entries)
    all_results, baseline = {}, None
    for i, (name, tok_src, model_src, default_out, training_seed, pretrained) in enumerate(entries):
        print(f"=== {name} ===", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(tok_src)
        model = AutoModelForCausalLM.from_pretrained(model_src).to(args.device).eval()
        if pretrained:
            window = getattr(model.config, "max_position_embeddings", None) or getattr(model.config, "n_positions", None)
            seq_len = min(window or args.max_context, args.max_context)
            start_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
            print(f"  pretrained model: context {seq_len} tokens, start token {tokenizer.convert_ids_to_tokens(start_id)!r}, "
                  f"vocab {len(tokenizer):,}", flush=True)
        else:
            seq_len, start_id = model.config.n_positions, None
        stride = args.stride or seq_len // 2
        out_dir = args.out_dir or default_out

        results = []
        if "wikipedia" in args.datasets:
            results.append(run_wikipedia(model, tokenizer, name, training_seed, languages, args.seed,
                                         args.num_samples, args.pilot_corpus_dir, args.min_chars, args.device,
                                         use_bf16, seq_len, stride, args.max_article_chars, out_dir, start_id,
                                         args.wikipedia_cache_dir))
        for dataset, examples_of in document_loaders(args).items():
            if dataset in args.datasets:
                results.append(run_documents(dataset, examples_of, model, tokenizer, name, training_seed, languages,
                                             args.device, use_bf16, seq_len, stride, args.max_article_chars, out_dir,
                                             start_id))
        if "sib200" in args.datasets:
            results.append(run_sib200(model, tokenizer, name, training_seed, languages, args.device,
                                      use_bf16, seq_len, stride, out_dir, start_id))
        if "annotated" in args.datasets or "annotated_hq" in args.datasets:
            results += run_annotated(model, tokenizer, name, training_seed, languages, args.annotated_table,
                                     args.hq_by, args.hq_fraction, args.device, use_bf16, seq_len, stride,
                                     args.max_article_chars, out_dir, start_id,
                                     hq_only="annotated" not in args.datasets)
        add_loss_diff(results, baseline)
        if i == 0:
            baseline = results

        (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        write_summary(out_dir / "summary.md", results)
        print(f"Wrote {out_dir / 'results.json'} and summary.md", flush=True)
        all_results[name] = results
        del model
        if args.device != "cpu":
            torch.cuda.empty_cache()

    if len(entries) > 1:
        comparison_file = args.comparison_file or (
            entries[0][3].parent.parent / "wiki_sib200_comparison.md" if not entries[0][5]
            else Path("checkpoints/hub_models/wiki_sib200_comparison.md"))
        write_comparison(comparison_file, [e[0] for e in entries], all_results)
        print(f"Wrote {comparison_file}", flush=True)


if __name__ == "__main__":
    main()
