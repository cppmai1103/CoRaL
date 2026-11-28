#!/bin/bash

# Training-seed variance of the token-budget curve (reviewers: "small gains, single seed"): random vs rr4 (ERPC),
# seeds 43/44 next to the existing seed-42 runs, at several budgets (default 50M 20M 5M; 10M was done by
# submit_seeds_10M.sh), both models, the budget-curve setting (submit_budget_curve.sh: the paper's LoRA CPT settings;
# below 50M the BUDGET prefix of the 50M selection, at 50M the whole selection as in the paper).
# What a seed changes: the LoRA initialisation, the document order and block packing, the batch order and dropout;
# for random, the seed also draws the documents: data/pilot_selected/random_50M_7languages_seed<seed>{,_olmo}, the
# same procedure as the paper's seed-42 selection (select_random.sh). Its order does not depend on the target, so its
# 10M prefix is the random_10M_..._seed<seed> selection the 10M seed runs used. rr4 selects by rater scores: the same
# documents for every seed.
#
#   select  4 CPU jobs: the seed-43/44 random 50M selections (Gemma- and OLMo-counted)    sh/rater/select_random.sh
#   train   1 GPU job per (budget, method, seed, model) without results yet; budgets in the BUDGETS order (longest
#           first by default, so the 12h Gemma 50M runs do not set the end)
#           -> checkpoints/lora_cpt/<model>/<method>_50M_7languages[_budget<B>]_ep1_seed<seed>/
#   eval    1 GPU job per (model, budget), after its training jobs (afterany): held-out perplexity, paper setting, of
#           the runs without results, then mean +- std over seeds 42/43/44
#           -> checkpoints/lora_cpt/<model>/seeds_<B>_ppl.md
#   gemini  (GEMINI_AFTER, default on) once no training job of this script is still pending, the Gemini-label rr4
#           training + eval (submit_gemini_rr4.sh FROM=train), so the seed runs get the GPUs first
#
# Submissions refused by the per-user QOS limits are retried every 5 minutes on both GPU partitions, so run it in the
# background:  nohup bash sh/pipelines/submit_seeds.sh >> logs/seeds_submit.log 2>&1 &
# Print the jobs only: DRY_RUN=1 bash ...   Subsets: MODELS=olmo BUDGETS="5M" SEEDS="43" bash ...
# Another method next to random/rr4, on 2 GPUs: METHODS=rr5 TABLE_METHODS="random rr4 rr5" BUDGETS=10M SEEDS="42 43 44" GPUS_10M=2 bash ...

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

MODELS="${MODELS:-gemma olmo}"
METHODS="${METHODS:-random rr4}"
BUDGETS="${BUDGETS:-50M 20M 5M}"
SEEDS="${SEEDS:-43 44}"          # trained here; the tables also use seed 42 (TABLE_SEEDS)
TABLE_SEEDS="${TABLE_SEEDS:-42 43 44}"
TABLE_METHODS="${TABLE_METHODS:-$METHODS}"   # methods in the seed tables (and evaluated when without results)
FULL=50M
POOL_DIR=data/pilot_corpus_7languages
DRY_RUN="${DRY_RUN:-0}"
GEMINI_AFTER="${GEMINI_AFTER:-1}"
GEMINI_SELECT_JOBS="${GEMINI_SELECT_JOBS:-gemma=441560 olmo=441570}"
GPU_PARTITIONS="${GPU_PARTITIONS:-long cscc-gpu-p}"
declare -A PARTITION_QOS=([long]=gpu-12 [cscc-gpu-p]=cscc-gpu-qos [cscc-cpu-p]=cscc-cpu-qos)
EXCLUDE="${EXCLUDE:-gpu-05,gpu-07,gpu-12,gpu-15,gpu-51,gpu-56,gpu-59}"

declare -A HF_ID=([gemma]=google/gemma-3-1b-pt [olmo]=allenai/OLMo-1B-hf)
declare -A RANDOM_TOKENIZER=([gemma]=google/gemma-3-270m [olmo]=allenai/OLMo-1B-hf)   # as the seed-42 selections
declare -A SEL_SUFFIX=([gemma]="" [olmo]=_olmo)
declare -A MICRO=([gemma]=2 [olmo]=4)
# hours per job: measured training 1.2/2.3/4.7/11.7h (Gemma) and 0.6/1.2/2.4/6h (OLMo) at 5/10/20/50M, + margin
# 50M on 2 GPUs (NPROC=2: torchrun, the same 32-sequence steps split over the GPUs, as the paper's OLMo cult 50M run:
# 3.5h instead of ~6h), so 50M limits are for 2 GPUs
declare -A TRAIN_HOURS=([gemma:5M]=3 [gemma:10M]=5 [gemma:20M]=8 [gemma:50M]=12 \
                        [olmo:5M]=2 [olmo:10M]=3 [olmo:20M]=5 [olmo:50M]=8)
declare -A GPUS=([5M]="${GPUS_5M:-1}" [10M]="${GPUS_10M:-1}" [20M]="${GPUS_20M:-1}" [50M]="${GPUS_50M:-2}")
EVAL_HOURS=4                      # ~15-20 min per run, 4 runs per (model, budget)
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
queued() { squeue -u "$USER" -h -o "%i %j" 2>/dev/null | awk -v n="$1" '$2 == n {print $1; exit}'; }   # job id by name
random_selection() { echo "data/pilot_selected/random_${FULL}_7languages_seed$2${SEL_SUFFIX[$1]}"; }   # <model> <seed>
selection() {   # <model> <method> <seed>
  if [ "$2" = random ] && [ "$3" != 42 ]; then random_selection "$1" "$3"
  else echo "data/pilot_selected/${2}_${FULL}_7languages${SEL_SUFFIX[$1]}"; fi
}
run_dir() {     # <model> <method> <budget> <seed>; the full budget is the whole selection (the paper's run names)
  local b=""; [ "$3" != "$FULL" ] && b="_budget$3"
  echo "checkpoints/lora_cpt/${HF_ID[$1]##*/}/${2}_${FULL}_7languages${b}_ep1_seed$4"
}

for K in $MODELS; do for M in $METHODS; do [ -f "$(selection "$K" "$M" 42)/documents.csv" ] \
  || { echo "ERROR: missing selection $(selection "$K" "$M" 42)" >&2; exit 1; }; done; done
for K in $MODELS; do for B in $BUDGETS; do [ -n "${TRAIN_HOURS[$K:$B]:-}" ] \
  || { echo "ERROR: no time limit for $K at $B" >&2; exit 1; }; done; done

log "=== select: random $FULL, seeds $SEEDS ==="
declare -A SELECT_JOB=()
if [[ " $METHODS " == *" random "* ]]; then
  for K in $MODELS; do for S in $SEEDS; do
    [ "$S" = 42 ] && continue
    SEL=$(random_selection "$K" "$S")
    # summary.json is written last: documents.csv alone may be a selection still being written
    if [ -f "$SEL/summary.json" ]; then log "select : $SEL exists, skipped"; continue; fi
    NAME="select-random$FULL-$S-$K"
    Q=$(queued "$NAME")
    if [ -n "$Q" ]; then SELECT_JOB[$K:$S]=$Q; log "select : job $Q already in the queue -> $SEL"; continue; fi
    J=$(export OUT=$SEL TOKENIZER=${RANDOM_TOKENIZER[$K]} SEED=$S TARGET_TOKENS=50000000 POOL_DIR \
               REFERENCE="data/pilot_selected/random_10M_7languages_seed$S${SEL_SUFFIX[$K]}/documents.csv"
        submit cscc-cpu-p --job-name="$NAME" sh/rater/select_random.sh)
    SELECT_JOB[$K:$S]=$J; log "select : job $J -> $SEL (its 10M prefix checked against the 10M seed-$S selection)"
  done; done
fi

log "=== train: budgets $BUDGETS x $METHODS x seeds $SEEDS x $MODELS ==="
declare -A TRAIN_JOBS=()   # per model:budget, colon-separated
OURS=""                    # every training job id of this script
for B in $BUDGETS; do for M in $METHODS; do for S in $SEEDS; do for K in $MODELS; do
  OUT=$(run_dir "$K" "$M" "$B" "$S")
  if [ -f "$OUT/results.json" ]; then log "train  : $OUT done, skipped"; continue; fi
  NAME="${TAG[$K]}-${SHORT[$M]}-$B-$S"
  Q=$(queued "$NAME")
  if [ -n "$Q" ]; then   # keep it as a dependency of the eval job and of the Gemini hand-off
    TRAIN_JOBS[$K:$B]="${TRAIN_JOBS[$K:$B]:+${TRAIN_JOBS[$K:$B]}:}$Q"; OURS="$OURS $Q"
    log "train  : job $Q ($NAME) already in the queue"; continue
  fi
  DEP=""; [ "$M" = random ] && [ -n "${SELECT_JOB[$K:$S]:-}" ] && DEP="--dependency=afterok:${SELECT_JOB[$K:$S]} --kill-on-invalid-dep=yes"
  TRAIN_BUDGET=$B; [ "$B" = "$FULL" ] && TRAIN_BUDGET=""
  N=${GPUS[$B]:-1}; MEM=$((64 * N))G
  J=$(export POOL_DIR MODEL=${HF_ID[$K]} SEED=$S SEQ_LEN=2048 LR=1e-4 WEIGHT_DECAY=0.01 \
             MICRO_BATCH_SIZE=${MICRO[$K]} EVAL_BATCH_SIZE=${MICRO[$K]} METHOD="${M}_${FULL}_7languages" \
             BUDGET=$TRAIN_BUDGET TRAIN_DATA="$(selection "$K" "$M" "$S")/documents.csv" NPROC=$N
      [ "$DRY_RUN" = 1 ] && echo "  [dry run] METHOD=$METHOD BUDGET=${BUDGET:-<whole>} SEED=$SEED MODEL=$MODEL NPROC=$NPROC TRAIN_DATA=$TRAIN_DATA" >&2
      submit "$GPU_PARTITIONS" $DEP --time="${TRAIN_HOURS[$K:$B]}:00:00" --mem=$MEM --gres=gpu:$N --exclude="$EXCLUDE" \
        --job-name="$NAME" sh/train/lora_cpt.sh)
  TRAIN_JOBS[$K:$B]="${TRAIN_JOBS[$K:$B]:+${TRAIN_JOBS[$K:$B]}:}$J"; OURS="$OURS $J"
  log "train  : job $J ($NAME, $N GPU, ${TRAIN_HOURS[$K:$B]}h limit) -> $OUT"
done; done; done; done

log "=== eval: paper setting + mean +- std over seeds $TABLE_SEEDS, per model and budget ==="
for B in $BUDGETS; do for K in $MODELS; do
  MODEL=${HF_ID[$K]}; ROOT="checkpoints/lora_cpt/${MODEL##*/}"
  FINALS=""; METHOD_SPECS=""
  for M in $TABLE_METHODS; do
    DIRS=""
    for S in $TABLE_SEEDS; do
      D=$(run_dir "$K" "$M" "$B" "$S"); DIRS="$DIRS${DIRS:+,}$D"
      [ -f "$D/ppl_paper/results.json" ] || FINALS="$FINALS $D/final"
    done
    METHOD_SPECS="$METHOD_SPECS${METHOD_SPECS:+|}$M=$DIRS"
  done
  [ -n "$FINALS" ] || { log "eval   : $MODEL $B every run has results"; continue; }
  NAME="${TAG[$K]}-ppl-seeds-$B"
  if [ -n "$(queued "$NAME")" ]; then log "eval   : $NAME already in the queue, skipped"; continue; fi
  DEP=""; [ -n "${TRAIN_JOBS[$K:$B]:-}" ] && DEP="--dependency=afterany:${TRAIN_JOBS[$K:$B]}"
  J=$(export MODELS="${FINALS# }" OUT_NAME=ppl_paper COMPARISON_FILE="$ROOT/ppl_paper_seeds_${B}_comparison.md" \
             SEED_TABLE_BASE="checkpoints/hub_models/${MODEL##*/}" SEED_TABLE_METHODS="$METHOD_SPECS" \
             SEED_TABLE_REFERENCE=random SEED_TABLE_OUTPUT="$ROOT/seeds_${B}_ppl.md" \
             SEED_TABLE_TITLE="${MODEL##*/}: $B tokens per language, seeds ${TABLE_SEEDS// /\/}, paper setting"
      submit "$GPU_PARTITIONS" $DEP --time="$EVAL_HOURS:00:00" --exclude="$EXCLUDE" --job-name="$NAME" sh/eval/eval_ppl_paper.sh)
  log "eval   : job $J ($NAME, after ${TRAIN_JOBS[$K:$B]:-nothing}) -> $ROOT/seeds_${B}_ppl.md"
done; done

if [ "$GEMINI_AFTER" = 1 ]; then
  log "=== gemini: waiting until no seed training job is pending ==="
  if [ "$DRY_RUN" != 1 ]; then
    while true; do
      P=$(squeue -u "$USER" -h -t PENDING -o "%i" 2>/dev/null) || { sleep 60; continue; }
      grep -qxF -f <(tr ' ' '\n' <<< "$OURS" | grep .) <<< "$P" || break
      sleep 600
    done
  fi
  log "gemini : submitting the Gemini-label rr4 training + eval"
  FROM=train SELECT_JOBS="$GEMINI_SELECT_JOBS" EXCLUDE="$EXCLUDE" DRY_RUN=$DRY_RUN bash sh/pipelines/submit_gemini_rr4.sh
fi
log "All submitted. Check progress: squeue -u $USER"
