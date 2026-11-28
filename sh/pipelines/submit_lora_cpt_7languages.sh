#!/bin/bash

# Gemma 3 1B (pt) + LoRA continued pretraining on the 7-language selections, TARGET_TOKENS (50M) Gemma tokens per
# language each (the selection counts with the trained model's own tokenizer), one 1-GPU job per selection. Validation/test loss come from the training run itself (split of
# data/pilot_corpus_7languages); no benchmark evaluation here.
#
#   prefetch  (login node) Gemma (model + tokenizer) into the Hugging Face cache; the jobs then run with
#             HF_HUB_OFFLINE=1, so compute nodes need no network
#   select    1 CPU job, sh/rater/select_llm.sh, skipped when every selection to train already exists
#             -> data/pilot_selected/{random,edu,cult,avg4,avg5,rr5}_50M_7languages/ (avg4 only for analysis)
#   train     one job per method, after select   sh/train/lora_cpt.sh
#             -> checkpoints/lora_cpt/gemma-3-1b-pt/<method>_50M_7languages_ep1_seed42/
#
# Run from the project root, on the login node:  bash sh/pipelines/submit_lora_cpt_7languages.sh
# Some methods only: METHODS="random avg5" bash ...   (add "base" for the untrained-model validation/test reference)
# Other seed / time limit: SEED=43 TIME=36:00:00 bash ...
# Selection still running (job 1234): WAIT_JOB=1234 bash ...   (no second select job; training starts after it succeeds)
# Other partition: PARTITION=cscc-gpu-p METHODS="avg5 rr5" bash ...   (cscc-gpu-qos: 2 running jobs, 48h; long/gpu-12: 8, 72h)
# Other base model, e.g. Qwen3 with one GPU per run (selections reused: same documents, budget counted in Gemma tokens):
#   MODEL=Qwen/Qwen3-0.6B-Base GPUS_PER_JOB=3 METHODS="random avg5 wavg5" TIME=30:00:00 bash ...
#   -> checkpoints/lora_cpt/Qwen3-0.6B-Base/<method>_50M_7languages_ep1_seed42/, training jobs named q7-...
# Other token budget, e.g. 100M Gemma tokens per language (the missing selections are made first, only those needed;
# ~700M tokens per run, so ~24h on one A100):
#   TARGET_TOKENS=100000000 BUDGET=100M TIME=36:00:00 METHODS="random avg5 wavg5" bash ...
#   -> checkpoints/lora_cpt/gemma-3-1b-pt/<method>_100M_7languages_ep1_seed42/, training jobs g7_100M-<method>
# Qwen at 100M (Gemma tokens, ~1.2B Qwen tokens per run) on cscc-gpu-p (48h limit), one GPU per run:
#   MODEL=Qwen/Qwen3-0.6B-Base TARGET_TOKENS=100000000 BUDGET=100M PARTITION=cscc-gpu-p TIME=48:00:00 MEM=80G \
#     METHODS="random wavg5" bash ...
# Intermediate checkpoints, e.g. Qwen2.5-0.5B at 100M with the model saved every 20% (4 checkpoints + final; validation at the same steps),
# then every checkpoint benchmarked by sh/pipelines/submit_checkpoint_eval.sh:
#   MODEL=Qwen/Qwen2.5-0.5B TARGET_TOKENS=100000000 BUDGET=100M PARTITION=cscc-gpu-p TIME=48:00:00 MEM=80G \
#     SAVE_CHECKPOINTS=4 METHODS="random wavg5" bash ...
# Several runs per job, one per GPU (sh/train/lora_cpt_multi.sh): GPUS_PER_JOB=2 PARTITION=cscc-gpu-p \
#   METHODS="avg5 rr5 random edu" bash ...   -> 2 jobs x 2 GPUs, i.e. 4 runs within cscc-gpu-qos's 2-job limit
# Quality-weighted loss (docs/05_loss.md) instead of selection: METHODS w<score> (wedu, wcult, wavg4, wavg5) train on the
# random selection with every token's loss weighted by that rater score (per-language normalized), same hyperparameters
#   -> checkpoints/lora_cpt/gemma-3-1b-pt/w<score>_50M_7languages_ep1_seed42/   compare with random_50M_7languages
#   both on one 2-GPU job: GPUS_PER_JOB=2 PARTITION=cscc-gpu-p METHODS="wedu wavg5" bash ...
#   one run on 2 GPUs (data parallel, ~2x faster, same updates): NPROC=2 PARTITION=cscc-gpu-p METHODS="wavg5" bash ...
#   (unweighted methods too: they then train with every loss weight 1, i.e. the ordinary loss)
# Qwen2.5-3B, 50M, 2 GPUs per run, both at once on cscc-gpu-p (2 jobs x 2 GPUs):
#   MODEL=Qwen/Qwen2.5-3B NPROC=2 PARTITION=cscc-gpu-p TIME=48:00:00 METHODS="random wavg5" bash ...

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

METHODS="${METHODS:-random edu cult avg5 rr5}"
TARGET_TOKENS="${TARGET_TOKENS:-50000000}"
BUDGET="${BUDGET:-50M}"
SUFFIX=_7languages
POOL_DIR=data/pilot_corpus_7languages
SCORES_ROOT=data/pilot_scores_7languages
MODEL="${MODEL:-google/gemma-3-1b-pt}"   # same tokenizer as gemma-3-270m, so its selections stay valid
# Selections count their budget in Gemma tokens whatever MODEL is trained (Qwen then sees ~1.7x as many of its own
# tokens), so every model trains on the same documents; Gemma is cached by the prefetch of earlier runs.
SELECT_TOKENIZER="${SELECT_TOKENIZER:-google/gemma-3-1b-pt}"
# Job-name prefix per base model (g7 = Gemma, q7 = Qwen, ...): the eval pipeline finds training jobs by name
# (another budget than 50M adds it, e.g. g7_100M-wavg5, so runs of different budgets never match each other's jobs)
# (g7 and q7 for the first two models; any other model gets its whole name, e.g. qwen253b7, so jobs of two models
# never match each other)
JOB_TAG="${JOB_TAG:-$(m=${MODEL##*/}; case "$m" in gemma-3-1b-pt|Qwen3-0.6B-Base) t=${m:0:1} ;; *) t=$(echo "$m" | tr -cd '[:alnum:]') ;; esac
                     echo "$t" | tr '[:upper:]' '[:lower:]')7$([ "$BUDGET" = 50M ] || echo "_$BUDGET")}"
SEED="${SEED:-42}"
# Training hyperparameters, sized for 1 A100 40GB: 32 x 2048 = 65,536 tokens per update. Gemma's 262k-vocab logits
# dominate memory (~5 GB per 2048-token sequence), so 2 sequences per forward/backward and 2 per eval batch; turn on
# GRADIENT_CHECKPOINTING=1 (or MICRO_BATCH_SIZE=1) only on CUDA out of memory.
SEQ_LEN="${SEQ_LEN:-2048}"
LR="${LR:-1e-4}"                             # cosine, 3% warmup, grad clip 1.0 (continue_pretrain_lora.py defaults)
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-2}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-2}"
MEM="${MEM:-64G}"                            # per run; packing needs ~28 bytes per training token (+ the CSV text)
TIME="${TIME:-20:00:00}"                     # measured ~12.3h per 350M-token run (8.3k tokens/s on an A100 40GB); no mid-run checkpoints, so keep headroom
EXCLUDE="${EXCLUDE:-gpu-05,gpu-12,gpu-15,gpu-51,gpu-59}"   # nodes whose GPUs failed earlier jobs (gpu-05: no GPU reachable; gpu-51: GPUs 2-3 missing)
PARTITION="${PARTITION:-long}"
declare -A PARTITION_QOS=([long]=gpu-12 [cscc-gpu-p]=cscc-gpu-qos)
QOS="${QOS:-${PARTITION_QOS[$PARTITION]}}"
NPROC="${NPROC:-1}"                         # >1: each run on this many GPUs (not with GPUS_PER_JOB)
GPUS_PER_JOB="${GPUS_PER_JOB:-1}"           # >1: group METHODS into jobs of this many runs, one GPU each
declare -A SHORT=([base]=base [random]=rand [edu]=edu [cult]=cult [avg4]=avg4 [avg5]=avg5 [rr5]=rr5)
WEIGHTED_ON=random                           # selection the w<score> runs train on
selection() { echo "data/pilot_selected/${1}_${BUDGET}${SUFFIX}"; }
weights() { if [[ "$1" =~ ^w(edu|cult|avg4|avg5)$ ]]; then echo "${1#w}"; fi; }   # w<score> -> <score>, else nothing

echo "=== prefetch: $MODEL ==="
source /apps/local/anaconda3/etc/profile.d/conda.sh
conda activate sea-rater
set -a; source .env; set +a   # HF_TOKEN (Gemma is gated)
# Shared cache: the login shell's XDG_CACHE_HOME (/tmp/$USER/cache) is local to the login node, so compute nodes
# would not find the prefetched model there; sbatch passes HF_HOME on to the jobs.
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
python - "$MODEL" <<'EOF'
import sys
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
snapshot_download(sys.argv[1])
AutoTokenizer.from_pretrained(sys.argv[1])
print("cached")
EOF
export HF_HUB_OFFLINE=1   # sbatch passes the environment on to the jobs

SELECT_JOB="${WAIT_JOB:-}"             # a select job already running: train after it instead of submitting another
MISSING=""
for M in $METHODS; do
  S=$M; [ -n "$(weights "$M")" ] && S=$WEIGHTED_ON
  [ "$M" = base ] || [ -f "$(selection "$S")/documents.csv" ] || [[ " $MISSING " == *" $S "* ]] || MISSING="$MISSING $S"
done
if [ -n "$WAIT_JOB" ]; then
  echo "select : waiting for running job $WAIT_JOB"
elif [ -n "$MISSING" ]; then
  # only the missing selections; top-score ones are compared with random, so random is (re)used from the same budget
  declare -A SCORE_DIR=([edu]=educational_value_mean [cult]=cultural_nuances_mean [avg4]=avg4_mean [avg5]=avg5_mean)
  TOP=""; for S in $MISSING; do [ -n "${SCORE_DIR[$S]}" ] && TOP="$TOP $S:${SCORE_DIR[$S]}"; done
  SEL_RANDOM=0; [[ " $MISSING " == *" random "* ]] && SEL_RANDOM=1
  SEL_RR=0; [[ " $MISSING " == *" rr5 "* ]] && SEL_RR=1
  # avg4/avg5 scores already combined: do not rewrite them (a weighted-loss job may be reading avg5_mean)
  COMB=1; [ -f "$SCORES_ROOT/avg4_mean/thai.csv" ] && [ -f "$SCORES_ROOT/avg5_mean/thai.csv" ] && COMB=0
  SELECT_JOB=$(SCORES_ROOT=$SCORES_ROOT POOL_DIR=$POOL_DIR N_LANGUAGES=7 OUT_PREFIX="" OUT_SUFFIX=$SUFFIX \
               SELECT_RANDOM=$SEL_RANDOM COMPARE_RATERS=0 ROUND_ROBIN=$SEL_RR COMBINE=$COMB TARGET_TOKENS=$TARGET_TOKENS \
               BUDGET=$BUDGET TOKENIZER=$SELECT_TOKENIZER TOP_METHODS="${TOP# }" \
               sbatch --parsable --time=8:00:00 --job-name=select-7l sh/rater/select_llm.sh)
  echo "select : job $SELECT_JOB (missing:$MISSING) -> data/pilot_selected/*_${BUDGET}${SUFFIX}"
else
  echo "select : every selection exists, skipped"
fi
DEP=${SELECT_JOB:+--dependency=afterok:$SELECT_JOB --kill-on-invalid-dep=yes}

run_name() { if [ "$1" = base ]; then echo base; else echo "${1}_${BUDGET}${SUFFIX}"; fi; }
out_dir() { echo "checkpoints/lora_cpt/${MODEL##*/}/$([ "$1" = base ] && echo base || echo "$(run_name "$1")_ep1_seed${SEED}")"; }
TRAIN_ENV=(POOL_DIR=$POOL_DIR MODEL=$MODEL SEED=$SEED SEQ_LEN=$SEQ_LEN LR=$LR WEIGHT_DECAY=$WEIGHT_DECAY
           MICRO_BATCH_SIZE=$MICRO_BATCH_SIZE EVAL_BATCH_SIZE=$EVAL_BATCH_SIZE GRADIENT_CHECKPOINTING=$GRADIENT_CHECKPOINTING
           SCORES_ROOT=$SCORES_ROOT SAVE_CHECKPOINTS=$SAVE_CHECKPOINTS
           EVALS_PER_EPOCH=${SAVE_CHECKPOINTS:+$((SAVE_CHECKPOINTS + 1))} BUDGET=)   # BUDGET here names the selection; for lora_cpt.sh it would mean "train on part of it"

if [ "$GPUS_PER_JOB" -gt 1 ]; then
  read -ra ALL <<< "$METHODS"
  for ((i = 0; i < ${#ALL[@]}; i += GPUS_PER_JOB)); do
    GROUP=("${ALL[@]:i:GPUS_PER_JOB}")
    RUNS=""; NAMES=""
    for M in "${GROUP[@]}"; do
      W=$(weights "$M"); RUNS="$RUNS $(run_name "$M")${W:+:$W:${WEIGHTED_ON}_${BUDGET}${SUFFIX}}"; NAMES="$NAMES${NAMES:+-}${SHORT[$M]:-$M}"; done
    N=${#GROUP[@]}
    JOB=$(env "${TRAIN_ENV[@]}" METHODS="${RUNS# }" \
          sbatch --parsable $DEP --partition="$PARTITION" --qos="$QOS" --time="$TIME" --gres=gpu:$N \
          --cpus-per-task=$((4 * N)) --mem=$((${MEM%G} * N))G --exclude="$EXCLUDE" --job-name="$JOB_TAG-$NAMES" \
          sh/train/lora_cpt_multi.sh)
    for M in "${GROUP[@]}"; do echo "train  : $(run_name "$M") job $JOB (log job-$JOB.$(run_name "$M").out) -> $(out_dir "$M")"; done
  done
else
  for M in $METHODS; do
    # base only evaluates validation/test: small, short job, so it fits gaps the training runs cannot
    if [ "$M" = base ]; then RES=(--time=3:00:00 --mem=24G); else RES=(--time="$TIME" --mem="$MEM"); fi
    W=$(weights "$M"); WEIGHT_ENV=()
    [ -n "$W" ] && WEIGHT_ENV=(LOSS_WEIGHTS=$W TRAIN_DATA=$(selection $WEIGHTED_ON)/documents.csv)
    if [ "$M" != base ] && [ "$NPROC" -gt 1 ]; then
      # several GPUs need the weighted-loss trainer: unweighted runs use it with every weight 1 (the same loss)
      [ -n "$W" ] || WEIGHT_ENV=(LOSS_WEIGHTS=uniform)
      WEIGHT_ENV+=(NPROC=$NPROC)
      RES=(--time="$TIME" --gres=gpu:$NPROC --mem=$((${MEM%G} * NPROC))G)
    fi
    JOB=$(env "${TRAIN_ENV[@]}" "${WEIGHT_ENV[@]}" METHOD="$(run_name "$M")" \
          sbatch --parsable $DEP --partition="$PARTITION" --qos="$QOS" "${RES[@]}" --exclude="$EXCLUDE" --job-name="$JOB_TAG-${SHORT[$M]:-$M}" \
          sh/train/lora_cpt.sh)
    echo "train  : $(run_name "$M") job $JOB -> $(out_dir "$M")"
  done
fi
echo "Check progress: squeue -u $USER"
