#!/bin/bash

# SLURM OPTIONS
#SBATCH --partition=long
#SBATCH --time=24:00:00
#SBATCH --job-name=lm-harness-multi
#SBATCH --error=job-%j.err
#SBATCH --output=job-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --mem=48GB
#SBATCH --gres=gpu:1
#SBATCH --qos=gpu-12

set -eo pipefail

# Several models evaluated one after another on ONE GPU with sh/eval/eval_lm_harness.sh (every setting -- BENCHMARKS,
# FULL, NUM_FEWSHOT, SHOTS, LANGUAGES, LIMIT -- passed through the environment exactly as for that script), then the
# comparison table. A model that fails is reported and skipped; the others still run.
#
# Full Global-MMLU test set (14,042 questions per language) for the five 50M LoRA runs:
#   RUNS="random edu cult avg5 rr5" BENCHMARKS=global_mmlu FULL=1 sbatch sh/eval/eval_lm_harness_multi.sh
# A run is a method name (folder <ROOT>/<method>_<BUDGET><SUFFIX>_ep1_seed<SEED>/final), or "base" (MODEL from the Hub,
# results under <ROOT>/base). Output per run: <run>/$EVAL_NAME/, comparison: <ROOT>/${EVAL_NAME}_comparison.md
# (difference from random when it is among RUNS). Datasets and models must be in the shared HF cache (offline job).

RUNS="${RUNS:?set RUNS, e.g. \"random edu cult avg5 rr5\"}"
MODEL_ID="${MODEL_ID:-google/gemma-3-1b-pt}"
BUDGET="${BUDGET:-50M}"
SUFFIX="${SUFFIX:-_7languages}"
SEED="${SEED:-42}"
NUM_FEWSHOT="${NUM_FEWSHOT:-5}"
export BENCHMARKS="${BENCHMARKS:-core}" FULL="${FULL:-}" NUM_FEWSHOT
ROOT="checkpoints/lora_cpt/${MODEL_ID##*/}"
EVAL_NAME="${EVAL_NAME:-lm_eval_${BENCHMARKS// /-}${FULL:+_full}_${NUM_FEWSHOT}shot}"

cd "$SLURM_SUBMIT_DIR"
echo "Working directory: $(pwd) | RUNS=$RUNS | BENCHMARKS=$BENCHMARKS${FULL:+ (full test sets)} | ${NUM_FEWSHOT}-shot" \
     "| EVAL_NAME=$EVAL_NAME"

OUT_DIRS=""; FAILED=""
for M in $RUNS; do
  if [ "$M" = base ]; then RUN_DIR="$ROOT/base"; TARGET="$MODEL_ID"; else RUN_DIR="$ROOT/${M}_${BUDGET}${SUFFIX}_ep1_seed${SEED}"; TARGET="$RUN_DIR/final"; fi
  echo "=== $M: $TARGET -> $RUN_DIR/$EVAL_NAME ($(date +%H:%M)) ==="
  if MODEL="$TARGET" OUTPUT_DIR="$RUN_DIR/$EVAL_NAME" bash sh/eval/eval_lm_harness.sh; then
    OUT_DIRS="$OUT_DIRS $RUN_DIR/$EVAL_NAME"
  else
    echo "=== $M: FAILED, continuing with the next run ===" >&2; FAILED="$FAILED $M"
  fi
done

if [ -n "$OUT_DIRS" ]; then
  source /apps/local/anaconda3/etc/profile.d/conda.sh
  conda activate sea-rater
  BASELINE="$ROOT/random_${BUDGET}${SUFFIX}_ep1_seed${SEED}/$EVAL_NAME"
  case " $OUT_DIRS " in *" $BASELINE "*) ;; *) BASELINE="" ;; esac
  python -m src.train_gpt2_from_scratch.eval_lm_harness compare --runs $OUT_DIRS ${BASELINE:+--baseline $BASELINE} \
    --output "$ROOT/${EVAL_NAME}_comparison.md"
  echo "Comparison: $ROOT/${EVAL_NAME}_comparison.md"
fi
[ -z "$FAILED" ] || { echo "Failed:$FAILED" >&2; exit 1; }
echo "Done: $RUNS"
