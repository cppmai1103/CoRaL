#!/bin/bash

# Token-budget curve: random vs rr4 (ERPC: round-robin over educational value, professionalism, reasoning and
# cleanliness) at smaller budgets than the paper's 50M tokens per language, for Gemma 3 1B and OLMo 1B.
# Each budget is its own LoRA run (all documents shuffled, its own cosine schedule), trained on the first B tokens per
# language of the 50M selection -- exactly the documents prepare_data.py would select for B (round-robin: whole
# rounds; random: whole groups of 5 in the seeded random order). See continue_pretrain_lora.py --budget.
# Hyperparameters are those of the 50M runs (LoRA r=16/alpha=32, lr 1e-4, weight decay 0.01, 32 x 2048 tokens/update).
#
#   prefetch  (login node) the models into the shared Hugging Face cache; the jobs run with HF_HUB_OFFLINE=1
#   select    rr4_50M_7languages{,_olmo} when missing: 1 CPU job per model (round-robin over the 4 dimensions,
#             5 documents per dimension per round, tokens counted with that model's tokenizer). random_50M_7languages
#             {,_olmo} must already exist (they are the documents of the 50M random runs).
#   check     the rr4 selection against the reported 50M rr4 run (its results.json: documents per language), when
#             that file is present: a mismatch stops the training jobs (afterok dependency)
#   train     one 1-GPU job per model x method x budget   sh/train/lora_cpt.sh
#             -> checkpoints/lora_cpt/<model>/<method>_50M_7languages_budget<B>_ep1_seed<SEED>/
#
# Run from the project root, on the login node:  bash sh/pipelines/submit_budget_curve.sh
# Print the jobs without submitting anything:     DRY_RUN=1 bash sh/pipelines/submit_budget_curve.sh
# Subsets: MODELS="olmo" METHODS="rr4" BUDGETS="10M" bash ...   Other seed: SEED=43 bash ...
# Other partition: PARTITION=cscc-gpu-p bash ...
#
# Before running, put the 50M rr4 runs' results.json where the check looks for them (from the Hub checkpoints repo):
#   checkpoints/lora_cpt/gemma-3-1b-pt/rr4_50M_7languages_ep1_seed42/results.json
#   checkpoints/lora_cpt/OLMo-1B-hf/rr4_50M_7languages_ep1_seed42/results.json
# Without them the recreated selection is used unverified (REQUIRE_CHECK=1: stop instead).
#
# Measured on an A100 40GB (50M runs): Gemma ~8.3k tokens/s, OLMo ~13.8k tokens/s. Training only, 7 languages:
#   budget   Gemma    OLMo
#   5M       ~1.2h    ~0.7h
#   10M      ~2.3h    ~1.4h
#   20M      ~4.7h    ~2.8h
# so ~27 GPU-hours for both models x 2 methods x 3 budgets, plus loading and the final validation/test evaluation.

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

MODELS="${MODELS:-gemma olmo}"
METHODS="${METHODS:-random rr4}"
BUDGETS="${BUDGETS:-5M 10M 20M}"
FULL="${FULL:-50M}"                          # the selection the budgets are cut from
TARGET_TOKENS="${TARGET_TOKENS:-50000000}"   # its size, for a selection made here (rr4)
SUFFIX=_7languages
POOL_DIR=data/pilot_corpus_7languages
SCORES_ROOT=data/pilot_scores_7languages
RR4_DIMS="educational_value professionalism reasoning cleanliness"   # rr5's order without cultural_nuances
PER_DIMENSION="${PER_DIMENSION:-5}"
SEED="${SEED:-42}"
SEQ_LEN="${SEQ_LEN:-2048}"
LR="${LR:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
REQUIRE_CHECK="${REQUIRE_CHECK:-0}"
DRY_RUN="${DRY_RUN:-0}"
EXCLUDE="${EXCLUDE:-gpu-05,gpu-07,gpu-12,gpu-15,gpu-51,gpu-56,gpu-59}"   # nodes whose GPUs failed earlier jobs (gpu-56: drops jobs after start, 2026-11-29)
PARTITION="${PARTITION:-long}"
declare -A PARTITION_QOS=([long]=gpu-12 [cscc-gpu-p]=cscc-gpu-qos)
QOS="${QOS:-${PARTITION_QOS[$PARTITION]}}"

# Per model: Hugging Face id, selection suffix (whose tokenizer counted the budget), micro/eval batch, tokens/s, job tag
declare -A HF_ID=([gemma]=google/gemma-3-1b-pt [olmo]=allenai/OLMo-1B-hf)
declare -A SEL_SUFFIX=([gemma]="" [olmo]=_olmo)
declare -A MICRO=([gemma]=2 [olmo]=4)       # Gemma's 262k-vocab logits need 2 sequences per forward pass
declare -A RATE=([gemma]=8300 [olmo]=13800)
declare -A TAG=([gemma]=g7b [olmo]=o7b)
declare -A SHORT=([random]=rand [rr4]=rr4 [edu]=edu [rr5]=rr5 [rr4worst]=rr4w)   # edu, rr5, rr4worst: their 50M selections must already exist

for K in $MODELS; do [ -n "${HF_ID[$K]}" ] || { echo "Unknown model $K (gemma, olmo)" >&2; exit 1; }; done
for M in $METHODS; do [ -n "${SHORT[$M]}" ] || { echo "Unknown method $M (random, rr4, edu, rr5, rr4worst)" >&2; exit 1; }; done

selection() { echo "data/pilot_selected/${1}_${FULL}${SUFFIX}${SEL_SUFFIX[$2]}"; }        # <method> <model key>
budget_tokens() { local b=$1; b=${b%M}; echo $((b * 1000000)); }                       # 10M -> 10000000
hours() {   # <model key> <budget>: training time x1.5 headroom + 1h for loading, packing and evaluation, rounded up
  local secs=$(( $(budget_tokens "$2") * 7 / ${RATE[$1]} ))
  echo $(( (secs * 3 / 2 + 3599) / 3600 + 1 ))
}
submit() {   # sbatch, or print it in a dry run (then returns a placeholder job id)
  if [ "$DRY_RUN" = 1 ]; then echo "  [dry run] sbatch $*" >&2; echo "DRYRUN$RANDOM"; else sbatch --parsable "$@"; fi
}

if [ "$DRY_RUN" != 1 ]; then
  echo "=== prefetch:$(for K in $MODELS; do printf ' %s' "${HF_ID[$K]}"; done) ==="
  source /apps/local/anaconda3/etc/profile.d/conda.sh
  conda activate sea-rater
  set -a; source .env; set +a   # HF_TOKEN (Gemma is gated)
  export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"   # shared with the compute nodes (login /tmp is node-local)
  python - $(for K in $MODELS; do printf ' %s' "${HF_ID[$K]}"; done) <<'EOF'
import sys
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
for model in sys.argv[1:]:
    snapshot_download(model)
    AutoTokenizer.from_pretrained(model)
    print("cached", model)
EOF
  export HF_HUB_OFFLINE=1   # sbatch passes the environment on to the jobs
fi

CHECK_FLAG=$([ "$REQUIRE_CHECK" = 1 ] || echo --allow-missing-reference)
for K in $MODELS; do
  MODEL=${HF_ID[$K]}
  echo "=== $MODEL ==="
  DEP=""
  if [[ " $METHODS " == *" random "* ]] && [ ! -f "$(selection random "$K")/documents.csv" ]; then
    echo "ERROR: $(selection random "$K")/documents.csv is missing: the 50M random selection the random runs used" >&2
    exit 1
  fi
  if [[ " $METHODS " == *" rr4 "* ]]; then
    RR4=$(selection rr4 "$K")
    REF="checkpoints/lora_cpt/${MODEL##*/}/rr4_${FULL}${SUFFIX}_ep1_seed42/results.json"
    CHECK="python -m src.train_gpt2_from_scratch.check_selection --selection $RR4/documents.csv --reference $REF $CHECK_FLAG"
    if [ -f "$RR4/documents.csv" ]; then
      echo "select : $RR4 exists, skipped"
      [ "$DRY_RUN" = 1 ] || $CHECK
    else
      # a bash job script, not --wrap (which runs under /bin/sh)
      JOB=$(export OUT=$RR4 TOKENIZER=$MODEL DIMS="$RR4_DIMS" POOL_DIR=$POOL_DIR SCORES_ROOT=$SCORES_ROOT \
                   PER_DIMENSION=$PER_DIMENSION TARGET_TOKENS=$TARGET_TOKENS REFERENCE=$REF \
                   ALLOW_MISSING_REFERENCE=$([ "$REQUIRE_CHECK" = 1 ] && echo 0 || echo 1)
            submit --job-name="select-rr4-$K" sh/rater/select_round_robin.sh)
      echo "select : job $JOB -> $RR4 (then checked against $REF)"
      DEP="--dependency=afterok:$JOB --kill-on-invalid-dep=yes"
    fi
  fi
  for B in $BUDGETS; do
    for M in $METHODS; do
      RUN="${M}_${FULL}${SUFFIX}"
      OUT="checkpoints/lora_cpt/${MODEL##*/}/${RUN}_budget${B}_ep1_seed${SEED}"
      if [ -f "$OUT/results.json" ]; then echo "train  : $OUT done, skipped"; continue; fi
      # base the dependency on rr4's selection only for rr4 runs: random's selection already exists
      D=""; [ "$M" = rr4 ] && D=$DEP
      # sbatch passes the environment on to the job: set lora_cpt.sh's variables in a subshell
      JOB=$(export POOL_DIR=$POOL_DIR MODEL=$MODEL SEED=$SEED SEQ_LEN=$SEQ_LEN LR=$LR WEIGHT_DECAY=$WEIGHT_DECAY \
                   MICRO_BATCH_SIZE=${MICRO[$K]} EVAL_BATCH_SIZE=${MICRO[$K]} METHOD=$RUN BUDGET=$B \
                   TRAIN_DATA="$(selection "$M" "$K")/documents.csv"
            [ "$DRY_RUN" = 1 ] && echo "  [dry run] METHOD=$METHOD BUDGET=$BUDGET MODEL=$MODEL TRAIN_DATA=$TRAIN_DATA" \
                                       "MICRO_BATCH_SIZE=$MICRO_BATCH_SIZE LR=$LR SEED=$SEED" >&2
            submit $D --partition="$PARTITION" --qos="$QOS" --time="$(hours "$K" "$B"):00:00" --mem=64G --gres=gpu:1 \
              --exclude="$EXCLUDE" --job-name="${TAG[$K]}-${SHORT[$M]}-$B" sh/train/lora_cpt.sh)
      echo "train  : $RUN budget $B ($(hours "$K" "$B")h limit) job $JOB -> $OUT"
    done
  done
done
echo "Check progress: squeue -u $USER"
