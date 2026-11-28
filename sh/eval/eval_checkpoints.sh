#!/bin/bash

# SLURM OPTIONS
#SBATCH --partition=cscc-gpu-p
#SBATCH --time=24:00:00
#SBATCH --job-name=eval-ckpt
#SBATCH --error=job-%j.err
#SBATCH --output=job-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --mem=48GB
#SBATCH --gres=gpu:1
#SBATCH --qos=cscc-gpu-qos

set -eo pipefail

# lm-evaluation-harness on every saved model of ONE training run, one after another on one GPU: each intermediate
# checkpoint (<RUN_DIR>/checkpoints/step*/final, from continue_pretrain_lora.py --save-checkpoints) and the final model
# (<RUN_DIR>/final), with sh/eval/eval_lm_harness.sh (BENCHMARKS, NUM_FEWSHOT, SHOTS, FULL, LIMIT passed through).
# Output: <checkpoint>/$EVAL_NAME/ and <RUN_DIR>/$EVAL_NAME/. Models already evaluated (summary.csv present) are
# skipped, so a rerun only does what is missing; a model that fails is reported and the others still run.
# Usually submitted by sh/pipelines/submit_checkpoint_eval.sh, after the training job.
#
# Run: RUN_DIR=checkpoints/lora_cpt/Qwen2.5-0.5B/random_100M_7languages_ep1_seed42 BENCHMARKS=all \
#        sbatch sh/eval/eval_checkpoints.sh

RUN_DIR="${RUN_DIR:?set RUN_DIR to a training run folder}"
NUM_FEWSHOT="${NUM_FEWSHOT:-5}"
export BENCHMARKS="${BENCHMARKS:-all}" NUM_FEWSHOT
EVAL_NAME="${EVAL_NAME:-lm_eval_$([ "$BENCHMARKS" = core ] || echo "${BENCHMARKS// /-}_")${NUM_FEWSHOT}shot}"

cd "$SLURM_SUBMIT_DIR"
MODELS=("$RUN_DIR"/checkpoints/step*/final "$RUN_DIR/final")
echo "Working directory: $(pwd) | RUN_DIR=$RUN_DIR | BENCHMARKS=$BENCHMARKS | ${NUM_FEWSHOT}-shot | EVAL_NAME=$EVAL_NAME" \
     "| ${#MODELS[@]} models"

FAILED=""
for FINAL in "${MODELS[@]}"; do
  OUT="$(dirname "$FINAL")/$EVAL_NAME"
  if [ ! -f "$FINAL/config.json" ]; then echo "=== $FINAL: missing, skipped ===" >&2; FAILED="$FAILED $FINAL"; continue; fi
  if [ -f "$OUT/summary.csv" ]; then echo "=== $FINAL: already evaluated ($OUT) ==="; continue; fi
  echo "=== $FINAL -> $OUT ($(date +%H:%M)) ==="
  MODEL="$FINAL" OUTPUT_DIR="$OUT" bash sh/eval/eval_lm_harness.sh || { echo "=== $FINAL: FAILED ===" >&2; FAILED="$FAILED $FINAL"; }
done
[ -z "$FAILED" ] || { echo "Failed or missing:$FAILED" >&2; exit 1; }
echo "Done: ${#MODELS[@]} models of $RUN_DIR"
