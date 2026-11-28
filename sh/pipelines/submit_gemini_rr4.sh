#!/bin/bash

# Gemini-label ablation (reviewer: "does the human-vs-LLM rating difference lead to better training?"): the paper's
# best selection, rr4 (ERPC: round-robin over educational value, professionalism, reasoning, cleanliness), with raters
# trained on Gemini labels instead of native-speaker labels. Everything else is the paper's pipeline:
#
#   dataset  (login node, seconds) data/rater_dataset_gemini_7languages/: the SAME annotated documents and per-dimension
#            train/validation/test splits as the human-label raters, train/validation labelled with Gemini
#            (gemini-3.1-flash-lite) scores, test kept on the human labels (src/prepare_llm_rater_dataset.py; inputs in
#            data/llm_score_gemini_7languages/: the 6 original files + the Burmese Unicode re-scoring)
#   raters   1 job, 4 GPUs: mmBERT raters for the 4 ERPC dimensions (Table 6 settings)  sh/rater/finetune_multi.sh
#            -> checkpoints/rater_gemini_7languages/finetuned/mean/<dimension>/ (evaluation_report.md: vs human test)
#   score    1 job, 4 GPUs: the 2.1M-document pool on the 4 dimensions               sh/rater/score_pool_multi.sh
#            -> data/pilot_scores_gemini_7languages/<dimension>_mean/
#   select   2 CPU jobs: rr4 with 50M tokens per language, Gemma- and OLMo-counted    sh/rater/select_round_robin.sh
#            -> data/pilot_selected/rr4gem_50M_7languages{,_olmo}/
#   train    2 GPU jobs: LoRA continued pretraining, the paper's settings, on the BUDGET (default 10M tokens per
#            language) prefix of the 50M selection -- as the human-label budget-curve runs (submit_budget_curve.sh)
#            sh/train/lora_cpt.sh -> checkpoints/lora_cpt/<model>/rr4gem_50M_7languages_budget10M_ep1_seed42/
#            (BUDGET= trains on the whole 50M selection: rr4gem_50M_7languages_ep1_seed42/)
#   eval     2 GPU jobs: held-out perplexity, paper setting, + tables next to base, random and rr4 (human) at the same
#            budget  sh/eval/eval_ppl_paper.sh -> checkpoints/lora_cpt/<model>/gemini_rr4_<budget>_ppl.md
#
# Each stage is submitted with --dependency=afterok on the previous one (a failure stops what follows). Submissions
# refused by the per-user QOS limits are retried every 5 minutes on both GPU partitions, so run it in the background:
#   nohup bash sh/pipelines/submit_gemini_rr4.sh > logs/gemini_rr4_submit.log 2>&1 &
# Print the jobs only: DRY_RUN=1 bash ...   One model: MODELS=olmo bash ...
# Only train + eval, after selection jobs already submitted: FROM=train SELECT_JOBS="gemma=<id> olmo=<id>" bash ...

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

MODELS="${MODELS:-gemma olmo}"
DIMS="educational_value professionalism reasoning cleanliness"   # rr4's ranking order (as for the human rr4)
LLM_DIR=data/llm_score_gemini_7languages
DATASET_DIR=data/rater_dataset_gemini_7languages
RATER_ROOT=checkpoints/rater_gemini_7languages/finetuned
SCORES_ROOT=data/pilot_scores_gemini_7languages
POOL_DIR=data/pilot_corpus_7languages
METHOD=rr4gem
FULL=50M
SEED=42
BUDGET="${BUDGET-10M}"     # tokens per language trained on; empty = the whole 50M selection
FROM="${FROM:-dataset}"    # dataset | train
TRAIN_GPUS="${TRAIN_GPUS:-2}"   # GPUs per training job (>1: torchrun, the same 32-sequence steps split over the GPUs)
declare -A SELECT_JOB=(); for kv in ${SELECT_JOBS:-}; do SELECT_JOB[${kv%%=*}]=${kv#*=}; done
DRY_RUN="${DRY_RUN:-0}"
GPU_PARTITIONS="${GPU_PARTITIONS:-long cscc-gpu-p}"
declare -A PARTITION_QOS=([long]=gpu-12 [cscc-gpu-p]=cscc-gpu-qos [cscc-cpu-p]=cscc-cpu-qos)
EXCLUDE="${EXCLUDE:-gpu-05,gpu-12,gpu-15,gpu-51,gpu-59}"

declare -A HF_ID=([gemma]=google/gemma-3-1b-pt [olmo]=allenai/OLMo-1B-hf)
declare -A SEL_SUFFIX=([gemma]="" [olmo]=_olmo)
declare -A MICRO=([gemma]=2 [olmo]=4)
declare -A TRAIN_TIME=([gemma]=20 [olmo]=14)   # hours, whole 50M; measured ~12.3h / ~7h per 350M-token run
declare -A TRAIN_TIME_10M=([gemma]=5 [olmo]=3)  # measured 2.5h / 1.4h (whole job) at 10M
declare -A TAG=([gemma]=g7 [olmo]=o7)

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

if [ "$FROM" = dataset ]; then
log "=== dataset -> $DATASET_DIR ==="
source /apps/local/anaconda3/etc/profile.d/conda.sh
conda activate sea-rater
[ -f .env ] && { set -a; source .env; set +a; }
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
python -m src.prepare_llm_rater_dataset --llm-dir "$LLM_DIR" --human-dir data/rater_dataset_7languages \
  --output-dir "$DATASET_DIR" | tail -6
for K in $MODELS; do python -c "from huggingface_hub import snapshot_download; snapshot_download('${HF_ID[$K]}')"; done
python -c "from huggingface_hub import snapshot_download; snapshot_download('jhu-clsp/mmBERT-base')"
export HF_HUB_OFFLINE=1

N=$(wc -w <<< "$DIMS")
if ls "$RATER_ROOT"/mean/*/model/model.safetensors >/dev/null 2>&1 && [ "$(ls -d "$RATER_ROOT"/mean/*/model | wc -l)" -ge "$N" ]; then
  log "raters : $RATER_ROOT exists, skipped"; RATER_DEP=""
else
  J=$(export DATASET_DIR RATER_ROOT DIMENSIONS="$DIMS" OUTPUT_ROOT=$RATER_ROOT
      submit "$GPU_PARTITIONS" --gres=gpu:$N --time=6:00:00 --exclude="$EXCLUDE" --job-name=gem-raters sh/rater/finetune_multi.sh)
  log "raters : job $J -> $RATER_ROOT/mean/"; RATER_DEP="--dependency=afterok:$J --kill-on-invalid-dep=yes"
fi

J=$(export DIMENSIONS="$DIMS" RATER_ROOT SCORES_ROOT POOL_DIR ALL_DOCUMENTS=1 POOLING=mean
    submit "$GPU_PARTITIONS" $RATER_DEP --gres=gpu:$N --time=24:00:00 --cpus-per-task=8 --mem=64G --exclude="$EXCLUDE" \
      --job-name=gem-score sh/rater/score_pool_multi.sh)
log "score  : job $J -> $SCORES_ROOT/"
SCORE_JOB=$J
fi

for K in $MODELS; do
  MODEL=${HF_ID[$K]}
  SEL="data/pilot_selected/${METHOD}_${FULL}_7languages${SEL_SUFFIX[$K]}"
  RUN="${METHOD}_${FULL}_7languages"
  B_SUFFIX=${BUDGET:+_budget$BUDGET}
  OUT="checkpoints/lora_cpt/${MODEL##*/}/${RUN}${B_SUFFIX}_ep1_seed${SEED}"
  ROOT="checkpoints/lora_cpt/${MODEL##*/}"
  if [ "$FROM" = train ]; then
    SJ=${SELECT_JOB[$K]:?FROM=train needs SELECT_JOBS with $K=<job id>}
    if [ "$DRY_RUN" != 1 ] && ! squeue -h -j "$SJ" 2>/dev/null | grep -q .; then
      # the selection job has left the queue: train without a dependency if it produced its selection
      [ -f "$SEL/documents.csv" ] && grep -q "^Done" "job-$SJ.out" 2>/dev/null \
        || { echo "ERROR: selection job $SJ is not in the queue and did not finish $SEL (job-$SJ.out)" >&2; exit 1; }
      log "select : job $SJ finished -> $SEL"; SEL_DEP=""
    else
      log "select : job $SJ (already submitted) -> $SEL"; SEL_DEP="--dependency=afterok:$SJ --kill-on-invalid-dep=yes"
    fi
  else
  SJ=$(export OUT=$SEL TOKENIZER=$MODEL DIMS="$DIMS" POOL_DIR SCORES_ROOT PER_DIMENSION=5 TARGET_TOKENS=50000000 REFERENCE=""
       submit cscc-cpu-p --dependency=afterok:$SCORE_JOB --kill-on-invalid-dep=yes --job-name="select-$METHOD-$K" \
         sh/rater/select_round_robin.sh)
  log "select : job $SJ -> $SEL"; SEL_DEP="--dependency=afterok:$SJ --kill-on-invalid-dep=yes"
  fi
  case "$BUDGET" in "") HOURS=${TRAIN_TIME[$K]} ;; 10M) HOURS=${TRAIN_TIME_10M[$K]} ;;
    *) echo "No time limit set for BUDGET=$BUDGET" >&2; exit 1 ;; esac
  JOB_NAME="${TAG[$K]}-$METHOD"
  TJ=$(export POOL_DIR MODEL SEED SEQ_LEN=2048 LR=1e-4 WEIGHT_DECAY=0.01 MICRO_BATCH_SIZE=${MICRO[$K]} \
              EVAL_BATCH_SIZE=${MICRO[$K]} METHOD=$RUN BUDGET=$BUDGET TRAIN_DATA="$SEL/documents.csv" NPROC=$TRAIN_GPUS
       submit "$GPU_PARTITIONS" $SEL_DEP --time="$HOURS:00:00" \
         --mem=$((64 * TRAIN_GPUS))G --gres=gpu:$TRAIN_GPUS --exclude="$EXCLUDE" --job-name="$JOB_NAME" sh/train/lora_cpt.sh)
  log "train  : job $TJ -> $OUT"
  L=${BUDGET:-$FULL}
  TABLE="base=checkpoints/hub_models/${MODEL##*/}|random $L=$ROOT/random_${FULL}_7languages${B_SUFFIX}_ep1_seed${SEED}"
  TABLE="$TABLE|rr4 $L=$ROOT/rr4_${FULL}_7languages${B_SUFFIX}_ep1_seed${SEED}|rr4 Gemini $L=$OUT"
  EJ=$(export MODELS="$OUT/final" OUT_NAME=ppl_paper TABLE_RUNS="$TABLE" TABLE_OUTPUT="$ROOT/gemini_rr4_${L}_ppl.md" \
              TABLE_PAPER_MODEL=$K TABLE_TITLE="${MODEL##*/}: rr4 (ERPC) with human-label vs Gemini-label raters, $L tokens per language, paper setting"
       submit "$GPU_PARTITIONS" --dependency=afterok:$TJ --kill-on-invalid-dep=yes --time=4:00:00 --exclude="$EXCLUDE" \
         --job-name="${TAG[$K]}-$METHOD-ppl" sh/eval/eval_ppl_paper.sh)
  log "eval   : job $EJ -> $ROOT/gemini_rr4_${L}_ppl.md"
done
log "All stages submitted. Check progress: squeue -u $USER"
