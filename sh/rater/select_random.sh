#!/bin/bash

# SLURM OPTIONS
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --time=4:00:00
#SBATCH --job-name=select-random
#SBATCH --error=job-%j.err
#SBATCH --output=job-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB

set -eo pipefail

# Random-baseline selection with a given seed (prepare_data.py --method random --select-by tokens: every pool document
# in a seeded shuffle order, kept 5 at a time until each language's running token count reaches TARGET_TOKENS), as the
# paper's random_50M_7languages{,_olmo} (seed 42). The order does not depend on the target, so the 10M selection is the
# same documents as the 10M prefix (--budget 10M) of a 50M selection with the same seed.
#   OUT=data/pilot_selected/random_10M_7languages_seed43 TOKENIZER=google/gemma-3-270m SEED=43 \
#   TARGET_TOKENS=10000000 sbatch sh/rater/select_random.sh
# REFERENCE=<documents.csv of a selection with the same seed> checks that the shorter of the two is the start of the
# longer one (per language, same documents in the same order): with SEED=42 and the paper's selection, it shows the procedure
# reproduces the paper's random baseline.

OUT="${OUT:?OUT (output selection folder) is required}"
TOKENIZER="${TOKENIZER:?TOKENIZER (whose tokens count the budget) is required}"
SEED="${SEED:?SEED is required}"
TARGET_TOKENS="${TARGET_TOKENS:-10000000}"
GROUP_SIZE="${GROUP_SIZE:-5}"
POOL_DIR="${POOL_DIR:-data/pilot_corpus_7languages}"
REFERENCE="${REFERENCE:-}"

cd "${SLURM_SUBMIT_DIR:-.}"
source /apps/local/anaconda3/etc/profile.d/conda.sh
conda activate sea-rater
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
[ -f .env ] && { set -a; source .env; set +a; }   # HF_TOKEN (gated tokenizers)
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

echo "=== random, seed $SEED, $TARGET_TOKENS $TOKENIZER tokens per language -> $OUT ==="
python -m src.train_gpt2_from_scratch.prepare_data --method random --seed "$SEED" --pool-dir "$POOL_DIR" \
  --output-dir "$OUT" --tokenizer "$TOKENIZER" --select-by tokens --target-tokens "$TARGET_TOKENS" \
  --group-size "$GROUP_SIZE"

if [ -n "$REFERENCE" ]; then
  python - "$OUT/documents.csv" "$REFERENCE" <<'EOF'
import csv, sys
from collections import defaultdict
csv.field_size_limit(sys.maxsize)
def ids(path):
    out = defaultdict(list)
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["language"]].append(row["doc_id"])
    return out
new, ref = ids(sys.argv[1]), ids(sys.argv[2])
# the shorter selection must be the start of the longer one (same documents, same order)
bad = [l for l in new if (lambda a, b: a != b[:len(a)])(*sorted((new[l], ref.get(l, [])), key=len))]
for l in sorted(new):
    print(f"  {l}: {len(new[l]):,} documents (reference {len(ref.get(l, [])):,}), "
          f"{'one is a prefix of the other' if l not in bad else 'DIFFER'}")
if bad or set(new) != set(ref):
    sys.exit(f"ERROR: neither is a prefix of the other ({sys.argv[2]}): {bad or sorted(set(new) ^ set(ref))}")
print(f"OK: the shorter of this selection and {sys.argv[2]} is the start of the longer one")
EOF
fi
echo "Done: $OUT"
