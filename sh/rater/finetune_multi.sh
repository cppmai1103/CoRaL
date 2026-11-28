#!/bin/bash

# SLURM OPTIONS
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --time=6:00:00
#SBATCH --job-name=ft-multi
#SBATCH --error=job-%j.err
#SBATCH --output=job-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --gres=gpu:4

set -eo pipefail

# Fine-tune one mmBERT rater per dimension (src.train_rater.finetune, the paper's Table 6 settings: its defaults with
# mean pooling, as for the human-label raters in checkpoints/rater_7languages), several dimensions at once inside ONE
# job, one process per GPU. Same environment as the human-label raters (transformers 5.14.1), no installs.
# Request as many GPUs as dimensions:
#   DATASET_DIR=data/rater_dataset_gemini_7languages OUTPUT_ROOT=checkpoints/rater_gemini_7languages/finetuned \
#   DIMENSIONS="educational_value professionalism reasoning cleanliness" sbatch --gres=gpu:4 sh/rater/finetune_multi.sh
# -> $OUTPUT_ROOT/mean/<dimension>/ (model/, predictions, evaluation_report.md against the HUMAN test labels)
# Logs: job-<id>.out and job-<id>.<dimension>.out (one per process).

DIMENSIONS="${DIMENSIONS:-educational_value professionalism reasoning cleanliness}"
DATASET_DIR="${DATASET_DIR:?DATASET_DIR (rater dataset: document_table.csv + split manifests) is required}"
OUTPUT_ROOT="${OUTPUT_ROOT:?OUTPUT_ROOT is required}"
POOLING="${POOLING:-mean}"

cd "${SLURM_SUBMIT_DIR:-.}"
read -ra DIMS <<< "$DIMENSIONS"
read -ra GPUS <<< "$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' ' ')"
echo "Working directory: $(pwd) | $DATASET_DIR -> $OUTPUT_ROOT/$POOLING | ${#DIMS[@]} dimensions on GPUs ${GPUS[*]}"
[ "${#DIMS[@]}" -le "${#GPUS[@]}" ] || { echo "ERROR: ${#DIMS[@]} dimensions but ${#GPUS[@]} GPU(s)" >&2; exit 1; }

source /apps/local/anaconda3/etc/profile.d/conda.sh
conda activate sea-rater
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
nvidia-smi || true
python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__)"

PIDS=()
for i in "${!DIMS[@]}"; do
  DIM=${DIMS[$i]}
  LOG="job-${SLURM_JOB_ID:-local}.${DIM}.out"
  echo "  $DIM -> GPU ${GPUS[$i]}, log $LOG"
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} python -m src.train_rater.finetune --dimension "$DIM" --pooling "$POOLING" \
    --document-table "$DATASET_DIR/document_table.csv" --split-manifest-dir "$DATASET_DIR" \
    --output-dir "$OUTPUT_ROOT/$POOLING" --device cuda > "$LOG" 2>&1 &
  PIDS+=($!)
done
FAILED=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then echo "  ${DIMS[$i]}: done"; else echo "  ${DIMS[$i]}: FAILED (job-${SLURM_JOB_ID:-local}.${DIMS[$i]}.out)" >&2; FAILED=1; fi
done
[ "$FAILED" = 0 ] && echo "Done: $OUTPUT_ROOT/$POOLING/{$(echo "$DIMENSIONS" | tr ' ' ',')}" || exit 1
