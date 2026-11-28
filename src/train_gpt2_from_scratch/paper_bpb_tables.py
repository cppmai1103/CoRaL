"""The paper's Tables 1 and 2 in bits per byte (BPB) instead of perplexity: same runs (base, random, E, ERPC, ERPC+CN),
same held-out sets and evaluation (eval_wiki_sib200.py, paper setting: <run>/ppl_paper/results.json).

BPB = summed loss / ln 2 / UTF-8 bytes of the text: unlike perplexity it does not depend on the tokenizer, so Gemma and
OLMo are directly comparable. BPB is a log-scale quantity (like loss), so the paper's geometric means of perplexity
become arithmetic means of BPB: per set, the mean over its languages (Table 1); Average, the mean over the four sets;
per language, the mean over the sets that cover it (Table 2; the Bible set has no Khmer).

  python -m src.train_gpt2_from_scratch.paper_bpb_tables --output figures/paper_tables_bpb
  -> figures/paper_tables_bpb.md and .txt   (runs without results yet are shown as "-")
"""

import argparse
import json
import statistics
from pathlib import Path

SETS = [("wikipedia", "Wikipedia"), ("flores_wikibooks", "FLORES+ (Wikibooks)"), ("ntrex", "NTREX"), ("bible", "eBible")]
LANGS = [("larger", "indo", "ind"), ("larger", "vie", "vie"), ("larger", "thai", "tha"), ("medium", "malay", "zsm"),
         ("smaller", "fil", "fil"), ("smaller", "khmer", "khm"), ("smaller", "burmese", "mya")]
MODELS = [("gemma-3-1b-pt", "Gemma-3-1B"), ("OLMo-1B-hf", "OLMo-1B")]
METHODS = [("base", "base"), ("random", "random"), ("edu", "E"), ("rr4", "ERPC"), ("rr5", "ERPC+CN")]


def run_dir(model: str, method: str) -> Path:
    if method == "base":
        return Path("checkpoints/hub_models") / model
    return Path("checkpoints/lora_cpt") / model / f"{method}_50M_7languages_ep1_seed42"


def load_bpb(directory: Path, out_name: str) -> dict[str, dict[str, float]] | None:
    """{set: {language: bits per byte}}, or None when the run has no results yet."""
    path = directory / out_name / "results.json"
    if not path.is_file():
        return None
    out = {r["dataset"]: {l: v["bits_per_byte"] for l, v in r["per_language"].items()}
           for r in json.loads(path.read_text(encoding="utf-8")) if r["dataset"] in dict(SETS)}
    return out if len(out) == len(SETS) else None


def scores(bpb: dict[str, dict[str, float]]) -> dict[str, float]:
    s = {label: statistics.mean(bpb[key].values()) for key, label in SETS}
    s["Average"] = statistics.mean(s[label] for _, label in SETS)
    for _, lang, code in LANGS:
        s[code] = statistics.mean(bpb[key][lang] for key, _ in SETS if lang in bpb[key])
    return s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("figures/paper_tables_bpb"), help="Path without extension")
    parser.add_argument("--out-name", default="ppl_paper")
    args = parser.parse_args()

    data = {}
    for model, _ in MODELS:
        for method, _ in METHODS:
            b = load_bpb(run_dir(model, method), args.out_name)
            data[model, method] = scores(b) if b else None
    missing = [f"{m} {x}" for (m, x), v in data.items() if v is None]

    def table(rows: list[tuple[str, str, str]], title: str, caption: str) -> tuple[list[str], list[str]]:
        """rows: (group label, row key, row label). Returns (markdown lines, plain-text lines)."""
        md = [f"## {title}", "", caption, "", "| Model | Row | " + " | ".join(l for _, l in METHODS) + " |",
              "|---|---|" + "---|" * len(METHODS)]
        txt = [title, caption, ""]
        width = 18
        for model, mlabel in MODELS:
            base = data[model, "base"]
            txt += [mlabel, f"{'':8}{'':22}" + "".join(f"{l:>{width}}" for _, l in METHODS)]
            for group, key, label in rows:
                vals = {m: (data[model, m][key] if data[model, m] else None) for m, _ in METHODS}
                trained = sorted((v, m) for m, v in vals.items() if m != "base" and v is not None)
                rank = {m: i for i, (_, m) in enumerate(trained)}
                cells_md, cells_txt = [], []
                for m, _ in METHODS:
                    v = vals[m]
                    if v is None:
                        cells_md.append("-"); cells_txt.append("-"); continue
                    if m == "base" or base is None:
                        cells_md.append(f"{v:.4f}"); cells_txt.append(f"{v:.4f}"); continue
                    d = v - base[key]
                    mark = {0: "**", 1: "_"}.get(rank[m], "")   # best bold, second underlined (as in the paper)
                    cells_md.append(f"{mark}{v:.4f}{mark} ({d:+.4f})".replace("-", "−"))
                    cells_txt.append(f"{v:.4f}{({0: '*', 1: '^'}.get(rank[m], ''))} ({d:+.4f})")
                md.append(f"| {mlabel} | {(group + ' ') if group else ''}{label} | " + " | ".join(cells_md) + " |")
                txt.append(f"{group:8}{label:22}" + "".join(f"{c:>{width}}" for c in cells_txt))
            txt.append("")
        return md + [""], txt

    note = ("Bits per byte (lower is better), paper setting, seed 42, 50M tokens per language. In brackets: change from "
            "the untrained base model. Best trained run per row in bold (* in the text version), second best "
            "underlined (^). BPB does not depend on the tokenizer, so values compare across models.")
    t1_md, t1_txt = table([("", label, label) for _, label in SETS] + [("", "Average", "Average")],
                          "Table 1 (bits per byte): held-out sets",
                          "Per set: mean BPB over its languages. Average: mean over the four sets.")
    t2_md, t2_txt = table([(g, code, code) for g, _, code in LANGS],
                          "Table 2 (bits per byte): languages",
                          "Per language: mean BPB over the held-out sets that cover it (eBible has no Khmer).")
    head = ["# Paper tables in bits per byte", "", note, ""]
    if missing:
        head += [f"Runs without paper-setting results yet (shown as -): {', '.join(missing)}", ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".md").write_text("\n".join(head + t1_md + t2_md) + "\n", encoding="utf-8")
    txt = "\n".join([note, *([f"Pending: {', '.join(missing)}"] if missing else []), ""] + t1_txt + [""] + t2_txt)
    args.output.with_suffix(".txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    print(f"Wrote {args.output}.md/.txt")


if __name__ == "__main__":
    main()
