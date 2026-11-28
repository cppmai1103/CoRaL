#!/bin/bash

# Benchmarks along training: every intermediate checkpoint and the final model of the 7-language LoRA runs trained with
# SAVE_CHECKPOINTS (sh/pipelines/submit_lora_cpt_7languages.sh), plus the untrained base model as the 0-token point.
#
#   prefetch  (login node) every benchmark dataset + the base model into the shared HF cache; jobs run offline
#   eval      one 1-GPU job per run (sh/eval/eval_checkpoints.sh): all its checkpoints, then final/, one after another.
#             A run still training (job <tag>-<method>, as submit_lm_harness_7languages.sh finds it) is evaluated
#             after it succeeds; base (sh/eval/eval_lm_harness.sh) unless already evaluated
#             -> <run>/checkpoints/step*/<EVAL_NAME>/, <run>/<EVAL_NAME>/, <ROOT>/base/<EVAL_NAME>/
#   curves    after every eval job (CPU): src/train_gpt2_from_scratch/checkpoint_curves.py
#             -> <ROOT>/checkpoint_curves_<BUDGET>/checkpoint_curves.{md,csv,png}
#
# Run from the project root, on the login node, after the training jobs are submitted:
#   MODEL=Qwen/Qwen2.5-0.5B BUDGET=100M METHODS="random wavg5" bash sh/pipelines/submit_checkpoint_eval.sh
# Other benchmarks: BENCHMARKS=core (or extra); other partition: PARTITION=long bash ...
# Redo only the curves (e.g. after a failed eval was rerun): CURVES_ONLY=1 bash ...

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

METHODS="${METHODS:-random wavg5}"
BUDGET="${BUDGET:-100M}"
SUFFIX=_7languages
MODEL="${MODEL:-Qwen/Qwen2.5-0.5B}"
SEED="${SEED:-42}"
NUM_FEWSHOT="${NUM_FEWSHOT:-5}"
BENCHMARKS="${BENCHMARKS:-all}"
TIME="${TIME:-24:00:00}"                     # 5 models per run (SAVE_CHECKPOINTS=4 + final), one after another
PARTITION="${PARTITION:-cscc-gpu-p}"
declare -A PARTITION_QOS=([long]=gpu-12 [cscc-gpu-p]=cscc-gpu-qos)
QOS="${QOS:-${PARTITION_QOS[$PARTITION]}}"
EXCLUDE="${EXCLUDE:-gpu-05,gpu-12,gpu-15,gpu-51,gpu-59}"   # nodes whose GPUs failed earlier jobs
declare -A SHORT=([base]=base [random]=rand [edu]=edu [cult]=cult [avg4]=avg4 [avg5]=avg5 [rr5]=rr5)
# same job tag as sh/pipelines/submit_lora_cpt_7languages.sh
JOB_TAG="${JOB_TAG:-$(m=${MODEL##*/}; case "$m" in gemma-3-1b-pt|Qwen3-0.6B-Base) t=${m:0:1} ;; *) t=$(echo "$m" | tr -cd '[:alnum:]') ;; esac
                     echo "$t" | tr '[:upper:]' '[:lower:]')7$([ "$BUDGET" = 50M ] || echo "_$BUDGET")}"
ROOT="checkpoints/lora_cpt/${MODEL##*/}"
EVAL_NAME="lm_eval_$([ "$BENCHMARKS" = core ] || echo "${BENCHMARKS// /-}_")${NUM_FEWSHOT}shot"
CURVES_DIR="$ROOT/checkpoint_curves_${BUDGET}"

source /apps/local/anaconda3/etc/profile.d/conda.sh
conda activate sea-rater
source .venv/lm-eval/bin/activate
set -a; source .env; set +a   # HF_TOKEN
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"   # shared with the compute nodes (login /tmp is node-local)

CURVE_RUNS=""
for M in $METHODS; do CURVE_RUNS="$CURVE_RUNS $M=$ROOT/${M}_${BUDGET}${SUFFIX}_ep1_seed${SEED}"; done
CURVES_CMD="python -m src.train_gpt2_from_scratch.checkpoint_curves --runs$CURVE_RUNS --base $ROOT/base/$EVAL_NAME \
  --eval-name $EVAL_NAME --output-dir $CURVES_DIR"
if [ -n "$CURVES_ONLY" ]; then eval "$CURVES_CMD"; exit 0; fi

echo "=== prefetch: benchmark datasets + $MODEL ==="
python -m src.train_gpt2_from_scratch.eval_lm_harness prefetch --benchmarks $BENCHMARKS 2>&1 | grep -E "^cached|Error|error" || true
python -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1]); print('cached', sys.argv[1])" "$MODEL"
export HF_HUB_OFFLINE=1   # sbatch passes the environment on to the jobs

EVAL_JOBS=""
if [ -f "$ROOT/base/$EVAL_NAME/summary.csv" ]; then
  echo "eval   : base already done -> $ROOT/base/$EVAL_NAME"
else
  JOB=$(MODEL=$MODEL OUTPUT_DIR="$ROOT/base/$EVAL_NAME" NUM_FEWSHOT=$NUM_FEWSHOT BENCHMARKS="$BENCHMARKS" \
        sbatch --parsable --partition="$PARTITION" --qos="$QOS" --time=12:00:00 --exclude="$EXCLUDE" \
        --job-name="h7-${JOB_TAG:0:1}-base" sh/eval/eval_lm_harness.sh)
  echo "eval   : base job $JOB -> $ROOT/base/$EVAL_NAME"
  EVAL_JOBS="$EVAL_JOBS:$JOB"
fi
for M in $METHODS; do
  RUN_DIR="$ROOT/${M}_${BUDGET}${SUFFIX}_ep1_seed${SEED}"
  DEP=""
  if [ ! -f "$RUN_DIR/final/config.json" ]; then
    TRAIN_JOB=$(squeue -h -u "$USER" -o "%i %j" | awk -v s="${SHORT[$M]:-$M}" -v t="$JOB_TAG-" \
                'index($2, t) == 1 { n = split(substr($2, length(t) + 1), a, "-"); for (i = 1; i <= n; i++) if (a[i] == s) { print $1; exit } }')
    if [ -z "$TRAIN_JOB" ]; then echo "eval   : $M skipped (no $RUN_DIR/final and no training job $JOB_TAG-${SHORT[$M]:-$M})"; continue; fi
    DEP="--dependency=afterok:$TRAIN_JOB --kill-on-invalid-dep=yes"
  fi
  JOB=$(RUN_DIR=$RUN_DIR NUM_FEWSHOT=$NUM_FEWSHOT BENCHMARKS="$BENCHMARKS" \
        sbatch --parsable $DEP --partition="$PARTITION" --qos="$QOS" --time="$TIME" --exclude="$EXCLUDE" \
        --job-name="c7-${JOB_TAG:0:1}-${SHORT[$M]:-$M}" sh/eval/eval_checkpoints.sh) || {
    echo "eval   : $M NOT submitted (sbatch refused it, see the error above)" >&2; continue; }
  echo "eval   : $M job $JOB${DEP:+ (after training job ${DEP#--dependency=afterok:})} -> $RUN_DIR/{checkpoints/step*/,}$EVAL_NAME"
  EVAL_JOBS="$EVAL_JOBS:$JOB"
done

JOB=$(sbatch --parsable ${EVAL_JOBS:+--dependency=afterany$EVAL_JOBS} --partition=cscc-cpu-p --qos=cscc-cpu-qos \
      --time=0:20:00 --mem=4G --ntasks=1 --job-name=c7-curves --output=job-%j.out --error=job-%j.err --wrap \
      "source /apps/local/anaconda3/etc/profile.d/conda.sh && conda activate sea-rater && $CURVES_CMD")
echo "curves : job $JOB (after all eval jobs) -> $CURVES_DIR/checkpoint_curves.{md,csv,png}"
echo "Check progress: squeue -u $USER"
