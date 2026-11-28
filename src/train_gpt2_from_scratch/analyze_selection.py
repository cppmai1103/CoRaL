"""Direct analysis of the training data: what do the raters pick? For each model's selections (Gemma-3-1B and OLMo-1B
count the budget with their own tokenizer) and each token budget (default 5M, 10M, 20M, 50M per language), take
exactly the documents that budget's training run used (the budget prefix of the 50M selection, cut as
continue_pretrain_lora.py --budget cuts it; checked against the runs' results.json), and compare the methods --
by default random, ERPC (rr4: round-robin over educational value, professionalism, reasoning and cleanliness),
E (edu: top educational-value scores) and ERPC+CN (rr5: rr4's round-robin plus cultural nuances) -- per language on:

  length    words (whitespace-separated; not meaningful for Thai, Khmer and Burmese, which do not separate words),
            UTF-8 bytes and characters per document, and the selection's own token count (the tokenizer that counted
            the budget)
  noise     repeated lines within a document, boilerplate lines (lines that recur across many documents of the
            language), short lines, menu-like lines, lines ending in sentence punctuation, URLs, e-mail addresses,
            web-interface phrases ("read more", "đăng nhập", "baca juga", ...), exact and near-duplicates within the
            selection (MinHash over character 5-grams), share of letters in the language's own script, share of
            non-alphabetic characters, digit and punctuation/symbol ratios
  diversity distinct-1/2/3: distinct n-grams / all n-grams over the first --ngram-tokens tokens of a document
            (subword tokens of --ngram-tokenizer, so the same unit for every script; a fixed window because the ratio
            falls with length; shorter documents are left out)

Length and overlap use every document. Text features use a deterministic sample per model, budget and language: the
documents with the smallest CRC32(doc_id), as many for every method as the smallest method has (at most
--sample-docs), so near-duplicate and boilerplate rates, which depend on the sample size, compare across methods.

Stages (run from the project root):
  features  python -m src.train_gpt2_from_scratch.analyze_selection features --out-dir data/selection_analysis
            -> doc_features.parquet (one row per sampled document and budget), selection_stats.parquet (every
               document: length, smallest budget it is in), meta.json
  report    python -m src.train_gpt2_from_scratch.analyze_selection report --out-dir data/selection_analysis
            -> report.md (tables per language and over languages), tables/*.csv
Slurm: sh/pipelines/submit_selection_analysis.sh
"""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import re
import sys
import unicodedata
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

csv.field_size_limit(sys.maxsize)

LANGUAGES = ["indo", "vie", "thai", "malay", "fil", "khmer", "burmese"]
LANGUAGE_NAMES = {"indo": "Indonesian", "vie": "Vietnamese", "thai": "Thai", "malay": "Malay", "fil": "Filipino",
                  "khmer": "Khmer", "burmese": "Burmese"}
DEFAULT_SETS = [f"{model}:{method}=data/pilot_selected/{name}_50M_7languages{suffix}"
                for model, suffix in [("gemma", ""), ("olmo", "_olmo")]
                for method, name in [("random", "random"), ("ERPC", "rr4"), ("E", "edu"), ("ERPC+CN", "rr5")]]

# --------------------------------------------------------------------------------------------------------------------
# Script of each language (letters and combining marks counted as "in the target script")
# --------------------------------------------------------------------------------------------------------------------
LATIN = [(0x41, 0x5A), (0x61, 0x7A), (0xC0, 0x24F), (0x300, 0x36F), (0x1E00, 0x1EFF)]
SCRIPT_RANGES = {
    "indo": LATIN, "vie": LATIN, "malay": LATIN, "fil": LATIN,
    "thai": [(0x0E00, 0x0E7F)],
    "khmer": [(0x1780, 0x17FF), (0x19E0, 0x19FF)],
    "burmese": [(0x1000, 0x109F), (0xA9E0, 0xA9FF), (0xAA60, 0xAA7F)],
}
NO_WORD_SPACES = {"thai", "khmer", "burmese"}

# --------------------------------------------------------------------------------------------------------------------
# Web-interface phrases (case-insensitive substrings). Heuristic: strong, unambiguous UI strings only.
# --------------------------------------------------------------------------------------------------------------------
UI_PHRASES = [
    # English (common on every web in the pool)
    "read more", "click here", "share this", "sign in", "log in", "sign up", "subscribe", "cookie", "privacy policy",
    "terms of use", "terms of service", "all rights reserved", "add to cart", "related posts", "leave a comment",
    "leave a reply", "posted by", "skip to content", "facebook", "twitter", "whatsapp", "instagram", "telegram",
    "pinterest", "youtube",
    # Vietnamese
    "xem thêm", "đăng nhập", "đăng ký", "chia sẻ", "tin liên quan", "bài viết liên quan", "trang chủ", "giỏ hàng",
    "bản quyền", "liên hệ",
    # Indonesian / Malay
    "baca juga", "selengkapnya", "hubungi kami", "berita terkait", "artikel terkait", "beranda", "keranjang",
    "hak cipta", "log masuk", "laman utama", "kongsi",
    # Filipino
    "magbasa pa", "ibahagi", "mag-login",
    # Thai
    "อ่านต่อ", "อ่านเพิ่มเติม", "เข้าสู่ระบบ", "สมัครสมาชิก", "แชร์", "ติดต่อเรา", "หน้าแรก", "ข่าวที่เกี่ยวข้อง", "ลิขสิทธิ์",
    # Khmer
    "អានបន្ត", "ចែករំលែក", "ទំនាក់ទំនង",
    # Burmese
    "ဆက်ဖတ်ရန်", "မျှဝေ",
]
UI_RE = re.compile("|".join(re.escape(p) for p in UI_PHRASES), re.IGNORECASE)
URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}")
MENU_SEP_RE = re.compile(r"\s[|»›•·]\s")
TERMINAL_RE = re.compile(r"[.!?…。！？:;\"”’»)\]၊။។៕]$")
DIGIT_RUN_RE = re.compile(r"\d+")
SPACE_RE = re.compile(r"\s+")

# --------------------------------------------------------------------------------------------------------------------
# Per-document text features
# --------------------------------------------------------------------------------------------------------------------
_CHAR_CLASS: dict[tuple[str, str], str] = {}


def char_class(ch: str, language: str) -> str:
    """letter_target / letter_other (letters and combining marks) / digit / punct (punctuation and symbols) / space /
    other (control, format, private use)."""
    key = (ch, language)
    c = _CHAR_CLASS.get(key)
    if c is None:
        cat = unicodedata.category(ch)
        if cat[0] in "LM":
            cp = ord(ch)
            c = "letter_target" if any(lo <= cp <= hi for lo, hi in SCRIPT_RANGES[language]) else "letter_other"
        elif cat[0] == "N":
            c = "digit"
        elif cat[0] in "PS":
            c = "punct"
        elif cat[0] == "Z" or ch in "\n\r\t":
            c = "space"
        else:
            c = "other"
        _CHAR_CLASS[key] = c
    return c


def norm_line(line: str) -> str:
    return SPACE_RE.sub(" ", DIGIT_RUN_RE.sub("0", line.strip().lower()))


def doc_lines(text: str) -> list[str]:
    return [l.strip() for l in text.splitlines() if l.strip()]


def text_features(text: str, language: str) -> dict:
    lines = doc_lines(text)
    n_lines = len(lines)
    line_chars = sum(len(l) for l in lines) or 1
    seen, dup_lines, dup_chars = set(), 0, 0
    for l in lines:
        k = norm_line(l)
        if k in seen:
            dup_lines += 1
            dup_chars += len(l)
        else:
            seen.add(k)
    counts = Counter()
    for ch, n in Counter(text).items():
        counts[char_class(ch, language)] += n
    letters = counts["letter_target"] + counts["letter_other"]
    non_space = sum(counts.values()) - counts["space"]
    n_chars = len(text)
    k_chars = max(n_chars, 1) / 1000
    return {
        "chars": n_chars,
        "bytes": len(text.encode("utf-8")),
        "words": len(text.split()),
        "lines": n_lines,
        "chars_per_line": line_chars / max(n_lines, 1),
        "dup_line_frac": dup_lines / max(n_lines, 1),
        "dup_line_char_frac": dup_chars / line_chars,
        "short_line_frac": sum(len(l) < 30 for l in lines) / max(n_lines, 1),
        "menu_line_frac": sum(len(MENU_SEP_RE.findall(" " + l + " ")) >= 2 for l in lines) / max(n_lines, 1),
        "terminal_punct_frac": sum(bool(TERMINAL_RE.search(l)) for l in lines) / max(n_lines, 1),
        "urls_per_1k": len(URL_RE.findall(text)) / k_chars,
        "has_email": int(bool(EMAIL_RE.search(text))),
        "ui_phrases_per_1k": len(UI_RE.findall(text)) / k_chars,
        "has_ui_phrase": int(bool(UI_RE.search(text))),
        "target_script_frac": counts["letter_target"] / letters if letters else float("nan"),
        "digit_frac": counts["digit"] / max(non_space, 1),
        "punct_symbol_frac": counts["punct"] / max(non_space, 1),
        "nonalpha_frac": (non_space - letters) / max(non_space, 1),
    }


NGRAM_ORDERS = (1, 2, 3)


def distinct_ngrams(ids: list[int], window: int) -> dict:
    """distinct-n over the first `window` tokens; NaN when the document is shorter."""
    if len(ids) < window:
        return {f"distinct_{n}": float("nan") for n in NGRAM_ORDERS}
    ids = ids[:window]
    return {f"distinct_{n}": len(set(zip(*(ids[i:] for i in range(n))))) / (window - n + 1) for n in NGRAM_ORDERS}


# --------------------------------------------------------------------------------------------------------------------
# Near-duplicates: MinHash over character 5-grams, LSH with 32 bands x 4 rows, verified at estimated Jaccard >= 0.8
# --------------------------------------------------------------------------------------------------------------------
N_PERM, BANDS, ROWS, SHINGLE, NEAR_DUP_JACCARD = 128, 32, 4, 5, 0.8
_rng = np.random.default_rng(12345)
PERM_A = (_rng.integers(1, 2**63, N_PERM, dtype=np.uint64) | np.uint64(1))
PERM_B = _rng.integers(0, 2**63, N_PERM, dtype=np.uint64)
SHINGLE_POW = np.array([1000003 ** (SHINGLE - 1 - j) % 2**64 for j in range(SHINGLE)], dtype=np.uint64)
MAX_SHINGLES = 20000


def minhash(text: str) -> np.ndarray | None:
    t = SPACE_RE.sub(" ", text.lower()).strip()
    if len(t) < 2 * SHINGLE:
        return None
    cp = np.frombuffer(t.encode("utf-32-le"), dtype=np.uint32).astype(np.uint64)
    win = np.lib.stride_tricks.sliding_window_view(cp, SHINGLE)
    with np.errstate(over="ignore"):
        h = np.unique((win * SHINGLE_POW).sum(axis=1))
        if len(h) > MAX_SHINGLES:
            h = h[:MAX_SHINGLES]   # the smallest hashes: a consistent subsample across documents
        return ((h[:, None] * PERM_A[None, :] + PERM_B[None, :]) >> np.uint64(32)).min(axis=0)


def near_duplicates(signatures: list[np.ndarray | None]) -> np.ndarray:
    """1 for each document with a near-duplicate (estimated Jaccard >= NEAR_DUP_JACCARD) elsewhere in the list."""
    flag = np.zeros(len(signatures), dtype=np.int8)
    valid = [i for i, s in enumerate(signatures) if s is not None]
    if not valid:
        return flag
    sig = np.stack([signatures[i] for i in valid])
    for b in range(BANDS):
        buckets = defaultdict(list)
        band = sig[:, b * ROWS:(b + 1) * ROWS]
        for row, key in enumerate(map(bytes, band)):
            buckets[key].append(row)
        for members in buckets.values():
            if len(members) < 2:
                continue
            # compare every member with the first few others (bounded for huge buckets of templated pages)
            heads = members[:20]
            for i in members:
                if flag[valid[i]]:
                    continue
                others = [j for j in heads if j != i]
                if not others:
                    continue
                agree = (sig[others] == sig[i]).mean(axis=1)
                hit = np.nonzero(agree >= NEAR_DUP_JACCARD)[0]
                if len(hit):
                    flag[valid[i]] = 1
                    flag[valid[others[hit[0]]]] = 1
    return flag


# --------------------------------------------------------------------------------------------------------------------
# Stage 1: features
# --------------------------------------------------------------------------------------------------------------------
def parse_sets(specs: list[str]) -> list[dict]:
    """MODEL:METHOD=PATH (a selection folder with documents.csv, or the csv)."""
    out = []
    for s in specs:
        key, _, path = s.partition("=")
        model, _, method = key.partition(":")
        if not method:
            raise SystemExit(f"--set {s}: expected MODEL:METHOD=PATH")
        p = Path(path)
        if p.is_dir():
            p = p / "documents.csv"
        if not p.is_file():
            raise SystemExit(f"selection {key}: {p} not found")
        out.append({"model": model, "method": method, "path": str(p)})
    return out


def rank_key(doc_id: str) -> int:
    return zlib.crc32(doc_id.encode("utf-8"))


def read_selection(task: tuple[dict, list[str], str, int, int, list[str]]):
    """One 50M selection, cut into the training data of every budget exactly as continue_pretrain_lora.py --budget
    does (load_budget_documents): per language, in file order, up to the first group -- round-robin round when the
    file has a `round` column, else `group_size` documents -- after which the running tokens_with_eos reaches the
    budget. The full budget is the whole file (the 50M runs train on it without --budget).
    Returns every document's length statistics with the index of the smallest budget it belongs to, and per
    (language, budget) the `sample_docs` documents with the smallest CRC32(doc_id), with their text."""
    spec, budget_labels, full_label, group_size, sample_docs, languages = task
    cuts = [parse_budget(b) for b in budget_labels if b != full_label]   # ascending, without the full budget
    nb = len(cuts) + 1                                                    # index len(cuts) = the full budget
    state = {l: {"cum": 0, "i": 0, "round": None, "k": 0} for l in languages}
    rows, heaps = [], {(l, j): [] for l in languages for j in range(nb)}
    with open(spec["path"], encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        has_round = "round" in reader.fieldnames
        for r in reader:
            lang = r["language"]
            st = state.get(lang)
            if st is None:
                continue
            if has_round and st["i"] and r["round"] != st["round"]:   # the previous row ended a round
                while st["k"] < len(cuts) and st["cum"] >= cuts[st["k"]]:
                    st["k"] += 1
            k = st["k"]
            n = int(r["tokens_with_eos"])
            st["cum"] += n
            st["i"] += 1
            st["round"] = r.get("round")
            if not has_round and st["i"] % group_size == 0:          # this row ended a group of group_size
                while st["k"] < len(cuts) and st["cum"] >= cuts[st["k"]]:
                    st["k"] += 1
            text = r["text"]
            rows.append({"model": spec["model"], "method": spec["method"], "language": lang, "doc_id": r["doc_id"],
                         "first_budget": k, "chars": len(text), "bytes": len(text.encode("utf-8")),
                         "words": len(text.split()), "tokens": int(r["tokens"])})
            item = (-rank_key(r["doc_id"]), r["doc_id"], text)        # max-heap on the key: keep the smallest
            for j in range(k, nb):
                h = heaps[(lang, j)]
                if len(h) < sample_docs:
                    heapq.heappush(h, item)
                elif item[0] > h[0][0]:
                    heapq.heapreplace(h, item)
    for lang, st in state.items():
        if st["i"] and st["k"] < len(cuts):
            raise SystemExit(f"{spec['path']} {lang}: {st['cum']:,} tokens, fewer than the {cuts[st['k']]:,} budget")
    samples = {key: sorted((-k, d, t) for k, d, t in h) for key, h in heaps.items()}
    print(f"[{spec['model']}:{spec['method']}] {len(rows):,} documents read from {spec['path']}", flush=True)
    return spec, rows, samples


def parse_budget(text: str) -> int:
    t = text.strip().upper()
    scale = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000}.get(t[-1:], 1)
    return int(float(t[:-1] if scale > 1 else t) * scale)


def language_features(task) -> list[dict]:
    """Features of every sampled document of one language (all models, methods and budgets). Per-document features
    are computed once per doc_id; near- and exact duplicates within each (model, method, budget) sample."""
    import os
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoTokenizer
    language, cells, boiler_min_docs, ngram_tokenizer, ngram_tokens = task
    texts = {d: t for docs in cells.values() for _, d, t in docs}
    # boilerplate lines: normalized lines in >= boiler_min_docs distinct sampled documents of the language
    line_docs = Counter()
    for t in texts.values():
        line_docs.update({norm_line(l) for l in doc_lines(t) if len(l.strip()) >= 4})
    boiler = {l for l, n in line_docs.items() if n >= boiler_min_docs}
    tok = AutoTokenizer.from_pretrained(ngram_tokenizer)
    ids_list = list(texts)
    token_ids = tok([texts[d][:ngram_tokens * 16] for d in ids_list], add_special_tokens=False)["input_ids"]
    feats, sigs = {}, {}
    for d, ids in zip(ids_list, token_ids):
        t = texts[d]
        f = text_features(t, language)
        lines = doc_lines(t)
        line_chars = max(sum(len(l) for l in lines), 1)
        f["boilerplate_line_char_frac"] = sum(len(l) for l in lines if norm_line(l) in boiler) / line_chars
        f["boilerplate_line_frac"] = sum(norm_line(l) in boiler for l in lines) / max(len(lines), 1)
        f.update(distinct_ngrams(ids, ngram_tokens))
        f["_exact"] = hash(SPACE_RE.sub(" ", t.strip().lower()))
        feats[d] = f
        sigs[d] = minhash(t)
    rows = []
    for (model, method, budget), docs in cells.items():
        near = near_duplicates([sigs[d] for _, d, _ in docs])
        exact = Counter(feats[d]["_exact"] for _, d, _ in docs)
        for i, (_, d, _) in enumerate(docs):
            f = {k: v for k, v in feats[d].items() if k != "_exact"}
            rows.append({"model": model, "method": method, "budget": budget, "language": language, "doc_id": d,
                         **f, "near_duplicate": int(near[i]), "exact_duplicate": int(exact[feats[d]["_exact"]] > 1)})
    print(f"[{language}] {len(texts):,} distinct documents, {len(rows):,} cell rows, {len(boiler):,} boilerplate lines",
          flush=True)
    return rows


def cmd_features(args) -> None:
    import pandas as pd
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = parse_sets(args.set or DEFAULT_SETS)
    budgets = sorted(args.budgets, key=parse_budget)
    full = budgets[-1]
    meta = {"sets": specs, "budgets": budgets, "full_budget": full, "group_size": args.group_size,
            "sample_docs": args.sample_docs, "boilerplate_min_docs": args.boilerplate_min_docs,
            "ngram_tokenizer": args.ngram_tokenizer, "ngram_tokens": args.ngram_tokens, "languages": args.languages}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    with ProcessPoolExecutor(min(len(specs), args.workers)) as ex:
        results = list(ex.map(read_selection, [(s, budgets, full, args.group_size, args.sample_docs, args.languages)
                                               for s in specs]))
    stats = pd.DataFrame([r for _, rows, _ in results for r in rows])
    stats.to_parquet(out / "selection_stats.parquet")
    # equal sample size within each (model, budget, language): the smallest method's documents, at most sample_docs
    size = {}
    for (model, lang), g in stats.groupby(["model", "language"]):
        for j, b in enumerate(budgets):
            size[(model, b, lang)] = min(args.sample_docs, int(g[g.first_budget <= j].groupby("method").size().min()))
    cells = defaultdict(dict)
    for spec, _, samples in results:
        for (lang, j), docs in samples.items():
            b = budgets[j]
            cells[lang][(spec["model"], spec["method"], b)] = docs[:size[(spec["model"], b, lang)]]
    del results
    tasks = [(lang, cells[lang], args.boilerplate_min_docs, args.ngram_tokenizer, args.ngram_tokens)
             for lang in args.languages]
    with ProcessPoolExecutor(min(len(tasks), args.workers)) as ex:
        rows = [r for part in ex.map(language_features, tasks) for r in part]
    pd.DataFrame(rows).to_parquet(out / "doc_features.parquet")
    print(f"wrote {out}/selection_stats.parquet, {out}/doc_features.parquet", flush=True)


# --------------------------------------------------------------------------------------------------------------------
# Stage 2: report
# --------------------------------------------------------------------------------------------------------------------
FEATURES = [  # (column, label, scale to %)
    ("dup_line_frac", "repeated lines (% of lines)", True),
    ("boilerplate_line_char_frac", "boilerplate lines (% of chars)", True),
    ("short_line_frac", "short lines <30 chars (% of lines)", True),
    ("menu_line_frac", "menu-like lines (% of lines)", True),
    ("terminal_punct_frac", "lines ending in sentence punctuation (%)", True),
    ("near_duplicate", "near-duplicate docs (%)", True),
    ("exact_duplicate", "exact-duplicate docs (%)", True),
    ("urls_per_1k", "URLs per 1k chars", False),
    ("has_ui_phrase", "docs with web-UI phrases (%)", True),
    ("ui_phrases_per_1k", "web-UI phrases per 1k chars", False),
    ("has_email", "docs with e-mail address (%)", True),
    ("target_script_frac", "letters in target script (%)", True),
    ("digit_frac", "digits (% of non-space chars)", True),
    ("punct_symbol_frac", "punct./symbols (% of non-space chars)", True),
    ("nonalpha_frac", "non-alphabetic chars (% of non-space chars)", True),
    ("distinct_1", "distinct-1 (unigrams, %)", True),
    ("distinct_2", "distinct-2 (bigrams, %)", True),
    ("distinct_3", "distinct-3 (trigrams, %)", True),
]
LENGTHS = [("tokens", "tokens per document (median; the model's own tokenizer)"),
           ("bytes", "UTF-8 bytes per document (median)"),
           ("words", "whitespace words per document (median; not words in Thai, Khmer, Burmese)")]
MODEL_NAMES = {"gemma": "Gemma-3-1B", "olmo": "OLMo-1B"}
MODEL_DIRS = {"gemma": "gemma-3-1b-pt", "olmo": "OLMo-1B-hf"}


def fmt(v: float, pct: bool = False, digits: int | None = None) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if pct:
        v *= 100
    if digits is None:
        digits = 0 if abs(v) >= 100 else 1 if abs(v) >= 10 else 2
    return f"{v:,.{digits}f}"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(r) + " |" for r in rows])


def run_dir(spec: dict, budget: str, full: str) -> Path:
    name = Path(spec["path"]).parent.name.removesuffix("_olmo")
    b = "" if budget == full else f"_budget{budget}"
    return Path("checkpoints/lora_cpt") / MODEL_DIRS.get(spec["model"], spec["model"]) / f"{name}{b}_ep1_seed42"


def cmd_report(args) -> None:
    import pandas as pd
    out = Path(args.out_dir)
    tables = out / "tables"
    tables.mkdir(exist_ok=True)
    meta = json.loads((out / "meta.json").read_text())
    budgets, full, specs = meta["budgets"], meta["full_budget"], meta["sets"]
    models = list(dict.fromkeys(s["model"] for s in specs))
    methods = list(dict.fromkeys(s["method"] for s in specs))
    ref = args.reference if args.reference in methods else methods[0]
    stats = pd.read_parquet(out / "selection_stats.parquet")
    feats = pd.read_parquet(out / "doc_features.parquet")
    langs = [l for l in meta["languages"] if l in set(stats.language)]
    cols = [(m, me) for m in models for me in methods]
    head = ["budget"] + [f"{MODEL_NAMES.get(m, m)}: {me}" for m, me in cols]
    S = [f"# Training data per budget: {', '.join(methods)} ({', '.join(MODEL_NAMES.get(m, m) for m in models)})\n",
         "Each budget's documents are exactly what that budget's training run used: the prefix of the 50M selection "
         f"cut as `continue_pretrain_lora.py --budget` cuts it ({full} = the whole selection). Each model has its own "
         "selections (budgets counted with its tokenizer). Values: mean over the "
         f"{len(langs)} languages of each language's value.\n"]

    def in_budget(df, j):
        return df[df.first_budget <= j]

    # ---------------- check against the training runs' results.json (documents per language)
    checked, bad = 0, []
    for s in specs:
        for j, b in enumerate(budgets):
            p = run_dir(s, b, full) / "results.json"
            if b == full or not p.is_file():
                continue
            sel = json.loads(p.read_text()).get("data", {}).get("budget", {}).get("selection", {})
            g = in_budget(stats[(stats.model == s["model"]) & (stats.method == s["method"])], j)
            mine = g.groupby("language").size().to_dict()
            for l in langs:
                checked += 1
                if l in sel and sel[l]["documents"] != mine.get(l):
                    bad.append(f"{s['model']}:{s['method']} {b} {l}: run {sel[l]['documents']}, here {mine.get(l)}")
    S.append(f"Check against the training runs: {checked - len(bad)}/{checked} (run, language) document counts match "
             "the runs' results.json" + (": " + "; ".join(bad) if bad else "") + ".\n")

    # ---------------- documents and overlap with the reference
    pool = {}
    for s in specs:
        f = Path(s["path"]).parent / "summary.json"
        if f.is_file():
            for e in json.loads(f.read_text()):
                pool.setdefault(e["language"], e.get("pool_docs"))
    ids = {k: set(g.doc_id) for k, g in stats.groupby(["model", "method", "language", "first_budget"])}

    def doc_ids(m, me, l, j):
        return set().union(*(ids.get((m, me, l, k), set()) for k in range(j + 1)))

    n_rows, o_rows, o_csv = [], [], []
    nsamp = feats.groupby(["model", "method", "budget", "language"]).size()
    for j, b in enumerate(budgets):
        nr, orow = [b], [b]
        for m, me in cols:
            tot = sum(len(doc_ids(m, me, l, j)) for l in langs)
            ns = sum(int(nsamp.get((m, me, b, l), 0)) for l in langs)
            nr.append(f"{tot:,} ({ns:,})")
            if me == ref:
                ch = [len(doc_ids(m, ref, l, j)) / pool[l] for l in langs if pool.get(l)]
                orow.append(f"chance {np.mean(ch) * 100:.1f}%")
                continue
            shares = []
            for l in langs:
                a, r_ = doc_ids(m, me, l, j), doc_ids(m, ref, l, j)
                sh = len(a & r_) / max(len(a), 1)
                shares.append(sh)
                o_csv.append({"model": m, "method": me, "budget": b, "language": l, "docs": len(a),
                              f"shared_with_{ref}": len(a & r_), "share": sh,
                              "chance": len(r_) / pool[l] if pool.get(l) else float("nan")})
            orow.append(f"{np.mean(shares) * 100:.1f}%")
        n_rows.append(nr)
        o_rows.append(orow)
    S.append("## Documents\n")
    S.append("Documents in the training data, summed over languages (in brackets: the text-feature sample, the same "
             "size for every method of a model, budget and language).\n")
    S.append(md_table(head, n_rows) + "\n")
    S.append(f"## Overlap with {ref}\n")
    S.append(f"Share of a method's documents that are also in {ref}'s training data at the same budget (by doc_id; "
             f"mean over languages). Under {ref}: the share expected by chance ({ref}'s share of the candidate pool).\n")
    S.append(md_table(head, o_rows) + "\n")
    pd.DataFrame(o_csv).to_csv(tables / "overlap.csv", index=False)

    # ---------------- length (every document)
    S.append("## Length (every document)\n")
    len_csv = []
    for col, label in LENGTHS:
        rows = []
        for j, b in enumerate(budgets):
            r = [b]
            for m, me in cols:
                g = in_budget(stats[(stats.model == m) & (stats.method == me)], j)
                med = g.groupby("language")[col].median().reindex(langs)
                r.append(fmt(med.mean()))
                len_csv += [{"feature": col, "model": m, "method": me, "budget": b, "language": l, "median": v}
                            for l, v in med.items()]
            rows.append(r)
        S.append(f"**{label}**\n")
        S.append(md_table(head, rows) + "\n")
    pd.DataFrame(len_csv).to_csv(tables / "length_per_language.csv", index=False)

    # ---------------- text features (sample)
    per_lang = feats.groupby(["model", "method", "budget", "language"])[[c for c, _, _ in FEATURES]].mean()
    per_lang.to_csv(tables / "features_per_language.csv")
    mean = per_lang.groupby(["model", "method", "budget"]).mean()
    S.append("## Text features (sample)\n")
    S.append(f"In brackets: number of languages where the method's value is higher than {ref}'s at the same model and "
             "budget.\n")
    summary_csv = []
    for col, label, pct in FEATURES:
        rows = []
        for b in budgets:
            r = [b]
            for m, me in cols:
                v = mean.loc[(m, me, b), col] if (m, me, b) in mean.index else float("nan")
                cell = fmt(v, pct)
                if me != ref and (m, ref, b) in mean.index:
                    a = per_lang.loc[(m, me, b)][col].reindex(langs)
                    rr = per_lang.loc[(m, ref, b)][col].reindex(langs)
                    cell += f" ({int((a > rr).sum())})"
                r.append(cell)
                summary_csv.append({"feature": col, "model": m, "method": me, "budget": b, "mean_over_languages": v})
            rows.append(r)
        S.append(f"**{label}**\n")
        S.append(md_table(head, rows) + "\n")
    pd.DataFrame(summary_csv).to_csv(tables / "features_mean_over_languages.csv", index=False)

    cov = feats.groupby(["model", "method"]).distinct_1.apply(lambda x: x.notna().mean())
    S.append("## Method notes\n")
    S.append(f"- Sample: per model, budget and language, the documents with the smallest CRC32(doc_id), as many for "
             f"every method as the smallest method has, at most {meta['sample_docs']:,}.\n"
             f"- Boilerplate lines: normalized lines (lower case, digit runs -> 0) of at least 4 characters in >= "
             f"{meta['boilerplate_min_docs']} distinct sampled documents of the language (all models, methods and "
             "budgets together).\n"
             f"- Near-duplicates: MinHash ({N_PERM} permutations) over character {SHINGLE}-grams, LSH {BANDS}x{ROWS}, "
             f"estimated Jaccard >= {NEAR_DUP_JACCARD}, within each sample.\n"
             "- Target script: letters and combining marks in the language's Unicode blocks over all letters and marks. "
             "Non-alphabetic: non-space characters that are not letters or combining marks.\n"
             f"- distinct-n: distinct n-grams / all n-grams over the first {meta['ngram_tokens']} tokens of a document "
             f"({meta['ngram_tokenizer']} tokens for both models' data, the same unit for every script); shorter "
             "documents are left out (" + ", ".join(f"{MODEL_NAMES.get(m, m)} {me} {v * 100:.0f}%"
                                                    for (m, me), v in cov.items()) + " of sampled documents kept).\n"
             "- Web-UI phrases: UI_PHRASES in analyze_selection.py.\n")
    (out / "report.md").write_text("\n".join(S), encoding="utf-8")
    print(f"wrote {out}/report.md and {tables}/", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("features", help="CPU: per-document features of every budget's training data")
    p.add_argument("--out-dir", default="data/selection_analysis")
    p.add_argument("--languages", nargs="+", default=LANGUAGES)
    p.add_argument("--set", action="append", metavar="MODEL:METHOD=PATH",
                   help=f"a 50M selection (folder with documents.csv); repeat. Default: {DEFAULT_SETS}")
    p.add_argument("--budgets", nargs="+", default=["5M", "10M", "20M", "50M"],
                   help="the largest is the whole selection")
    p.add_argument("--group-size", type=int, default=5, help="as continue_pretrain_lora.py --group-size")
    p.add_argument("--sample-docs", type=int, default=10000, help="text-feature sample per model/method/budget/language")
    p.add_argument("--boilerplate-min-docs", type=int, default=5)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--ngram-tokenizer", default="google/gemma-3-1b-pt", help="tokens for distinct-n")
    p.add_argument("--ngram-tokens", type=int, default=256, help="distinct-n window (first N tokens)")

    p = sub.add_parser("report", help="CPU: tables")
    p.add_argument("--out-dir", default="data/selection_analysis")
    p.add_argument("--reference", default="random")

    args = parser.parse_args()
    {"features": cmd_features, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
