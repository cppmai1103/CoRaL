#!/bin/bash

# Training-seed variance at 10M tokens per language (reviewers: "small gains, single seed"): random, rr4 (ERPC),
# edu (E) and rr5 (ERPC+CN), seeds 42/43/44, both models, the budget-curve setting (submit_budget_curve.sh: LoRA CPT
# on the 10M prefix of each method's 50M selection, the paper's hyperparameters). What a seed changes: the LoRA
# initialisation, the document order and block packing, the batch order and dropout; for random, the seed also draws
# the documents (data/pilot_selected/random_10M_7languages_seed<seed>{,_olmo}: the same procedure as the paper's
# seed-42 selection, whose 10M prefix it reproduces exactly). rr4, edu and rr5 select by rater scores, so their
# documents are the same for every seed.
#
#   select  4 CPU jobs: the seed-43/44 random selections (Gemma- and OLMo-counted)       sh/rater/select_random.sh
#   train   1 GPU job per (model, method, seed) without results yet: 20 (random and rr4 seed 42 are the budget-curve
#           runs) -> checkpoints/lora_cpt/<model>/<method>_50M_7languages_budget10M_ep1_seed<seed>/
#   eval    1 GPU job per model, after its training jobs (afterany): held-out perplexity, paper setting, of the runs
#           without results, then mean +- std over seeds -> checkpoints/lora_cpt/<model>/seeds_10M_ppl.md
#   gemini  (GEMINI_AFTER, default on) once no training job of this script is still pending, the Gemini-label rr4
#           training + eval (submit_gemini_rr4.sh FROM=train), so the seed runs get the GPUs first
#
# Submissions refused by the per-user QOS limits are retried every 5 minutes on both GPU partitions, so run it in the
# background:  nohup bash sh/pipelines/submit_seeds_10M.sh > logs/seeds_10M_submit.log 2>&1 &
# Print the jobs only: DRY_RUN=1 bash ...   Subsets: MODELS=olmo METHODS="random rr4" SEEDS="43 44" bash ...
# Later methods with one table over all: METHODS="edu rr5" TABLE_METHODS="random rr4 edu rr5" bash ...

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

MODELS="${MODELS:-gemma olmo}"
METHODS="${METHODS:-random rr4 edu rr5}"   # submission order: the random-vs-rr4 comparison first
SEEDS="${SEEDS:-42 43 44}"
TABLE_METHODS="${TABLE_METHODS:-$METHODS}"  # methods in the seed table (and evaluated when without results)
BUDGET=10M
FULL=50M
POOL_DIR=data/pilot_corpus_7languages
DRY_RUN="${DRY_RUN:-0}"
GEMINI_AFTER="${GEMINI_AFTER:-1}"
GEMINI_SELECT_JOBS="${GEMINI_SELECT_JOBS:-gemma=441560 olmo=441570}"
GPU_PARTITIONS="${GPU_PARTITIONS:-long cscc-gpu-p}"
declare -A PARTITION_QOS=([long]=gpu-12 [cscc-gpu-p]=cscc-gpu-qos [cscc-cpu-p]=cscc-cpu-qos)
EXCLUDE="${EXCLUDE:-gpu-05,gpu-12,gpu-15,gpu-51,gpu-59}"

declare -A HF_ID=([gemma]=google/gemma-3-1b-pt [olmo]=allenai/OLMo-1B-hf)
declare -A RANDOM_TOKENIZER=([gemma]=google/gemma-3-270m [olmo]=allenai/OLMo-1B-hf)   # as the seed-42 selections
declare -A SEL_SUFFIX=([gemma]="" [olmo]=_olmo)
declare -A MICRO=([gemma]=2 [olmo]=4)
declare -A TRAIN_HOURS=([gemma]=5 [olmo]=3)    # measured whole jobs at 10M: 2.5h / 1.4h
declare -A EVAL_HOURS=([gemma]=6 [olmo]=6)     # ~15-20 min per run, up to 10 runs
declare -A TAG=([gemma]=g7s [olmo]=o7s)
declare -A SHORT=([random]=rand [rr4]=rr4 [edu]=edu [rr5]=rr5)

log() { echo "$(date '+%F %T') $*"; }
# sbatch with retries on the QOS submit limit; $1 = space-separated partitions, rest = sbatch arguments
submit() {
  local parts=$1; shift
  if [ "$DRY_RUN" = 1 ]; then echo "  [dry run] sbatch --partition={$parts} $*" >&2; echo "DRYRUN$RANDOM"; return; fi
  local out
  for _ in $(seq 1 576); do   # up to 48h
    for p in $parts; do
      if out=$(sbatch --parsable --partition="$p" --qos="${PARTITION_QOS[$p]}" "$@" 2>&1); then echo "$out"; return; fi
      grep -qE "QOSMax|submit limit|AssocMax" <<< "$out" || { echo "ERROR: sbatch $*: $out" >&2; exit 1; }
    done
    sleep 300
  done
  echo "ERROR: still refused after 48h: sbatch $*" >&2; exit 1
}
random_selection() { echo "data/pilot_selected/random_${BUDGET}_7languages_seed$2${SEL_SUFFIX[$1]}"; }   # <model> <seed>
selection() {   # <model> <method> <seed>
  if [ "$2" = random ] && [ "$3" != 42 ]; then random_selection "$1" "$3"
  else echo "data/pilot_selected/${2}_${FULL}_7languages${SEL_SUFFIX[$1]}"; fi
}
run_dir() { echo "checkpoints/lora_cpt/${HF_ID[$1]##*/}/${2}_${FULL}_7languages_budget${BUDGET}_ep1_seed$3"; }

for K in $MODELS; do for M in $METHODS; do [ -f "$(selection "$K" "$M" 42)/documents.csv" ] \
  || { echo "ERROR: missing selection $(selection "$K" "$M" 42)" >&2; exit 1; }; done; done

log "=== select: random, seeds other than 42 ==="
declare -A SELECT_JOB=()
if [[ " $METHODS " == *" random "* ]]; then
  for K in $MODELS; do for S in $SEEDS; do
    [ "$S" = 42 ] && continue
    SEL=$(random_selection "$K" "$S")
    # summary.json is written last: documents.csv alone may be a selection still being written
    if [ -f "$SEL/summary.json" ]; then log "select : $SEL exists, skipped"; continue; fi
    Q=$(squeue -u "$USER" -h -o "%i %j" 2>/dev/null | awk -v n="select-random-$S-$K" '$2 == n {print $1; exit}')
    if [ -n "$Q" ]; then SELECT_JOB[$K:$S]=$Q; log "select : job $Q already in the queue -> $SEL"; continue; fi
    J=$(export OUT=$SEL TOKENIZER=${RANDOM_TOKENIZER[$K]} SEED=$S TARGET_TOKENS=10000000 POOL_DIR
        submit cscc-cpu-p --job-name="select-random-$S-$K" sh/rater/select_random.sh)
    SELECT_JOB[$K:$S]=$J; log "select : job $J -> $SEL"
  done; done
fi

log "=== train: $METHODS x seeds $SEEDS x $MODELS, $BUDGET tokens per language ==="
declare -A TRAIN_JOBS=()   # per model, colon-separated
OURS=""                    # every training job id of this script
for M in $METHODS; do for S in $SEEDS; do for K in $MODELS; do
  OUT=$(run_dir "$K" "$M" "$S")
  if [ -f "$OUT/results.json" ]; then log "train  : $OUT done, skipped"; continue; fi
  NAME="${TAG[$K]}-${SHORT[$M]}-$S"
  Q=$(squeue -u "$USER" -h -o "%i %j" 2>/dev/null | awk -v n="$NAME" '$2 == n {print $1; exit}')
  if [ -n "$Q" ]; then   # keep it as a dependency of the eval job and of the Gemini hand-off
    TRAIN_JOBS[$K]="${TRAIN_JOBS[$K]:+${TRAIN_JOBS[$K]}:}$Q"; OURS="$OURS $Q"
    log "train  : job $Q ($NAME) already in the queue"; continue
  fi
  DEP=""; [ -n "${SELECT_JOB[$K:$S]:-}" ] && [ "$M" = random ] && DEP="--dependency=afterok:${SELECT_JOB[$K:$S]} --kill-on-invalid-dep=yes"
  J=$(export POOL_DIR MODEL=${HF_ID[$K]} SEED=$S SEQ_LEN=2048 LR=1e-4 WEIGHT_DECAY=0.01 \
             MICRO_BATCH_SIZE=${MICRO[$K]} EVAL_BATCH_SIZE=${MICRO[$K]} METHOD="${M}_${FULL}_7languages" BUDGET=$BUDGET \
             TRAIN_DATA="$(selection "$K" "$M" "$S")/documents.csv"
      [ "$DRY_RUN" = 1 ] && echo "  [dry run] METHOD=$METHOD BUDGET=$BUDGET SEED=$SEED MODEL=$MODEL TRAIN_DATA=$TRAIN_DATA" >&2
      submit "$GPU_PARTITIONS" $DEP --time="${TRAIN_HOURS[$K]}:00:00" --mem=64G --gres=gpu:1 --exclude="$EXCLUDE" \
        --job-name="$NAME" sh/train/lora_cpt.sh)
  TRAIN_JOBS[$K]="${TRAIN_JOBS[$K]:+${TRAIN_JOBS[$K]}:}$J"; OURS="$OURS $J"
  log "train  : job $J ($NAME) -> $OUT"
done; done; done

log "=== eval: paper setting + mean +- std over seeds ==="
for K in $MODELS; do
  MODEL=${HF_ID[$K]}; ROOT="checkpoints/lora_cpt/${MODEL##*/}"
  FINALS=""; METHOD_SPECS=""
  for M in $TABLE_METHODS; do
    DIRS=""
    for S in $SEEDS; do
      D=$(run_dir "$K" "$M" "$S"); DIRS="$DIRS${DIRS:+,}$D"
      [ -f "$D/ppl_paper/results.json" ] || FINALS="$FINALS $D/final"
    done
    METHOD_SPECS="$METHOD_SPECS${METHOD_SPECS:+|}$M=$DIRS"
  done
  [ -n "$FINALS" ] || { log "eval   : $MODEL every run has results"; continue; }
  DEP=""; [ -n "${TRAIN_JOBS[$K]:-}" ] && DEP="--dependency=afterany:${TRAIN_JOBS[$K]}"
  J=$(export MODELS="${FINALS# }" OUT_NAME=ppl_paper COMPARISON_FILE="$ROOT/ppl_paper_seeds_10M_comparison.md" \
             SEED_TABLE_BASE="checkpoints/hub_models/${MODEL##*/}" SEED_TABLE_METHODS="$METHOD_SPECS" \
             SEED_TABLE_REFERENCE=random SEED_TABLE_OUTPUT="$ROOT/seeds_10M_ppl.md" \
             SEED_TABLE_TITLE="${MODEL##*/}: $BUDGET tokens per language, seeds ${SEEDS// /\/}, paper setting"
      submit "$GPU_PARTITIONS" $DEP --time="${EVAL_HOURS[$K]}:00:00" --exclude="$EXCLUDE" --job-name="${TAG[$K]}-ppl-seeds" \
        sh/eval/eval_ppl_paper.sh)
  log "eval   : job $J (after ${TRAIN_JOBS[$K]:-nothing}) -> $ROOT/seeds_10M_ppl.md"
done

if [ "$GEMINI_AFTER" = 1 ]; then
  log "=== gemini: waiting until no seed training job is pending ==="
  if [ "$DRY_RUN" != 1 ]; then
    while squeue -h -t PENDING -o "%i" 2>/dev/null | grep -qxF -f <(tr ' ' '\n' <<< "$OURS" | grep .); do sleep 600; done
  fi
  log "gemini : submitting the Gemini-label rr4 training + eval"
  FROM=train SELECT_JOBS="$GEMINI_SELECT_JOBS" DRY_RUN=$DRY_RUN bash sh/pipelines/submit_gemini_rr4.sh
fi
log "All submitted. Check progress: squeue -u $USER"
