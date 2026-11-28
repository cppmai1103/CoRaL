"""Check that a selection (documents.csv) holds the same documents per language as an earlier training run used.

A recreated selection (e.g. rr4, whose documents.csv was not kept) must match the run that produced the reported
results before smaller budgets are trained from it. The run's results.json records, per language, the number of
training documents and tokens; this compares them with the selection.

    python -m src.train_gpt2_from_scratch.check_selection \\
        --selection data/pilot_selected/rr4_50M_7languages_olmo/documents.csv \\
        --reference checkpoints/lora_cpt/OLMo-1B-hf/rr4_50M_7languages_ep1_seed42/results.json

Exit code 0: identical counts; 1: a mismatch; 2: no reference (unless --allow-missing-reference, then 0).
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path


def selection_counts(path: Path) -> tuple[Counter, Counter]:
    csv.field_size_limit(sys.maxsize)
    docs, tokens = Counter(), Counter()
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            docs[row["language"]] += 1
            tokens[row["language"]] += int(row["tokens_with_eos"])
    return docs, tokens


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selection", type=Path, required=True, help="documents.csv of the selection")
    parser.add_argument("--reference", type=Path, required=True, help="results.json of the run trained on it")
    parser.add_argument("--allow-missing-reference", action="store_true")
    args = parser.parse_args()

    if not args.reference.is_file():
        print(f"check: no reference {args.reference}; the selection is NOT verified against the reported run")
        return 0 if args.allow_missing_reference else 2
    reference = json.loads(args.reference.read_text(encoding="utf-8"))["data"]["train"]
    docs, tokens = selection_counts(args.selection)

    ok = set(docs) == set(reference)
    if not ok:
        print(f"check: languages differ: selection {sorted(docs)} vs reference {sorted(reference)}")
    for language in sorted(set(docs) | set(reference)):
        ref = reference.get(language, {})
        same = docs[language] == ref.get("documents")
        ok &= same
        print(f"check: {language:8} selection {docs[language]:>7,} docs {tokens[language]:>12,} tokens | "
              f"reference {ref.get('documents', 0):>7,} docs {ref.get('tokens', 0):>12,} tokens "
              f"{'OK' if same else 'MISMATCH'}")
    print(f"check: {'identical document counts' if ok else 'MISMATCH'}: {args.selection} vs {args.reference}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
