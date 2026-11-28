#!/bin/bash

# Held-out perplexity of the token-budget curve (sh/pipelines/submit_budget_curve.sh) with the paper's setting
# (sh/eval/eval_ppl_paper.sh: Wikipedia, FLORES+ Wikibooks, NTREX, eBible; text normalized like the training data),
# and the paper-style tables (Tables 1-2) per model.
#
#   prepare    (login node) download the 50M random/rr4 models (final/) from the Hub checkpoints repo when missing,
#              cache the base models, download/sample the held-out sets once (data/eval_sets/)
#   reference  1 GPU job per model, no dependency: base + random 50M + rr4 50M. Its table section "Reproduction check"
#              compares them with the paper's Table 1 -- if they match, the evaluation reproduces the paper's setting
#   budget     1 GPU job per model, after its training jobs (afterany, found by job name) and its reference job:
#              random/rr4 x 5M/10M/20M, then the tables over all 9 runs
#              -> checkpoints/lora_cpt/<model>/budget_curve_ppl.md
#
# Run from the project root, on the login node:  bash sh/pipelines/submit_budget_eval.sh
# Print the jobs only: DRY_RUN=1 bash ...   One model: MODELS=olmo bash ...   Reference jobs only: STAGES=reference bash ...
# Other partition: PARTITION=cscc-gpu-p bash ...

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

MODELS="${MODELS:-gemma olmo}"
STAGES="${STAGES:-reference budget}"
BUDGETS="${BUDGETS:-5M 10M 20M}"
METHODS="${METHODS:-random rr4}"
FULL=50M
SUFFIX=_7languages
SEED="${SEED:-42}"
OUT_NAME="${OUT_NAME:-ppl_paper}"
DATASETS="wikipedia flores_wikibooks ntrex bible"
HUB_REPO="${HUB_REPO:-cppmai/sea7-checkpoints}"
DRY_RUN="${DRY_RUN:-0}"
EXCLUDE="${EXCLUDE:-gpu-05,gpu-12,gpu-15,gpu-51,gpu-59}"
PARTITION="${PARTITION:-long}"
declare -A PARTITION_QOS=([long]=gpu-12 [cscc-gpu-p]=cscc-gpu-qos)
QOS="${QOS:-${PARTITION_QOS[$PARTITION]}}"

declare -A HF_ID=([gemma]=google/gemma-3-1b-pt [olmo]=allenai/OLMo-1B-hf)
declare -A TAG=([gemma]=g7b [olmo]=o7b)          # training job names: <tag>-<rand|rr4>-<budget>
declare -A TIME_REF=([gemma]=8 [olmo]=6)          # hours: 3 models
declare -A TIME_BUDGET=([gemma]=14 [olmo]=10)     # hours: 6 models + tables
for K in $MODELS; do [ -n "${HF_ID[$K]}" ] || { echo "Unknown model $K (gemma, olmo)" >&2; exit 1; }; done

root() { echo "checkpoints/lora_cpt/${HF_ID[$1]##*/}"; }
run_dir() { echo "$(root "$1")/${2}_${FULL}${SUFFIX}$([ -n "$3" ] && echo "_budget$3")_ep1_seed${SEED}"; }   # <model> <method> [budget]
submit() {
  if [ "$DRY_RUN" = 1 ]; then echo "  [dry run] sbatch $*" >&2; echo "DRYRUN$RANDOM"; else sbatch --parsable "$@"; fi
}

if [ "$DRY_RUN" != 1 ]; then
  source /apps/local/anaconda3/etc/profile.d/conda.sh
  conda activate sea-rater
  set -a; source .env; set +a   # HF_TOKEN (Gemma and FLORES+ are gated)
  export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
  echo "=== prepare: 50M models, base models, held-out sets ==="
  PATTERNS=()
  for K in $MODELS; do for M in random rr4; do
    D=$(run_dir "$K" "$M"); [ -f "$D/final/model.safetensors" ] || PATTERNS+=("${D#checkpoints/}/final/*")
  done; done
  python - "$HUB_REPO" "${PATTERNS[@]}" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, patterns = sys.argv[1], sys.argv[2:]
if patterns:
    snapshot_download(repo, allow_patterns=patterns, local_dir="checkpoints")
    print("downloaded:", *patterns, sep="\n  ")
else:
    print("50M models present")
EOF
  python - $(for K in $MODELS; do printf ' %s' "${HF_ID[$K]}"; done) <<'EOF'
import sys
from huggingface_hub import snapshot_download
for model in sys.argv[1:]:
    snapshot_download(model)
    print("cached", model)
EOF
  python -m src.train_gpt2_from_scratch.eval_wiki_sib200 --prepare-only --datasets $DATASETS \
    --pilot-corpus-dir data/pilot_corpus_7languages 2>&1 | grep -vE "wikipedia/.*parquet" | tail -30
  export HF_HUB_OFFLINE=1
fi

for K in $MODELS; do
  BASE=${HF_ID[$K]}
  echo "=== $BASE ==="
  REF_JOB=""
  if [[ " $STAGES " == *" reference "* ]]; then
    REF_JOB=$(export MODELS="$BASE $(run_dir "$K" random)/final $(run_dir "$K" rr4)/final" OUT_NAME=$OUT_NAME \
                     COMPARISON_FILE="$(root "$K")/ppl_paper_reference_comparison.md"
              submit --partition="$PARTITION" --qos="$QOS" --time="${TIME_REF[$K]}:00:00" --exclude="$EXCLUDE" \
                --job-name="${TAG[$K]}-ppl-ref" sh/eval/eval_ppl_paper.sh)
    echo "reference : job $REF_JOB (base, random $FULL, rr4 $FULL)"
  fi
  if [[ " $STAGES " == *" budget "* ]]; then
    FINALS=""; TABLE="base=checkpoints/hub_models/${BASE##*/}"
    for B in $BUDGETS; do for M in $METHODS; do
      FINALS="$FINALS $(run_dir "$K" "$M" "$B")/final"; TABLE="$TABLE|$M $B=$(run_dir "$K" "$M" "$B")"
    done; done
    for M in $METHODS; do TABLE="$TABLE|$M $FULL=$(run_dir "$K" "$M")"; done
    # wait for this model's training jobs still in the queue, and for the reference job (the tables need its runs)
    TRAIN_JOBS=$(squeue -u "$USER" -h -o "%i %j" 2>/dev/null | awk -v t="${TAG[$K]}-" 'index($2, t) == 1 && $2 !~ /-ppl-/ {print $1}' | paste -sd: -)
    DEPS=$(echo "$TRAIN_JOBS${REF_JOB:+:$REF_JOB}" | sed 's/^://')
    BUDGET_JOB=$(export MODELS="${FINALS# }" OUT_NAME=$OUT_NAME COMPARISON_FILE="$(root "$K")/ppl_paper_budget_comparison.md" \
                        TABLE_RUNS="$TABLE" TABLE_OUTPUT="$(root "$K")/budget_curve_ppl.md" TABLE_PAPER_MODEL=$K \
                        TABLE_TITLE="${BASE##*/}: random vs rr4 (ERPC) across token budgets, paper setting"
                 submit ${DEPS:+--dependency=afterany:$DEPS} --partition="$PARTITION" --qos="$QOS" \
                   --time="${TIME_BUDGET[$K]}:00:00" --exclude="$EXCLUDE" --job-name="${TAG[$K]}-ppl-budget" sh/eval/eval_ppl_paper.sh)
    echo "budget    : job $BUDGET_JOB (after ${DEPS:-nothing}) -> $(root "$K")/budget_curve_ppl.md"
  fi
done
echo "Check progress: squeue -u $USER"
