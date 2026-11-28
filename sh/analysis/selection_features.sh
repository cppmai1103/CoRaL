#!/bin/bash

# SLURM OPTIONS
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --time=8:00:00
#SBATCH --job-name=sel-features
#SBATCH --error=job-%j.err
#SBATCH --output=job-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160GB

# Direct analysis of the training data (analyze_selection.py features + report): per model (Gemma, OLMo), method
# (random, ERPC, E, ERPC+CN) and budget (5M/10M/20M/50M), the documents that training run used: length, noise,
# non-alphabetic share, n-gram diversity and overlap with random -> $OUT_DIR/report.md
#   SETS="gemma:random=data/pilot_selected/random_50M_7languages olmo:random=..._olmo ..."   (default: all 8)
#   sbatch sh/analysis/selection_features.sh

set -eo pipefail
OUT_DIR="${OUT_DIR:-data/selection_analysis_budgets}"
SETS="${SETS:-}"
BUDGETS="${BUDGETS:-5M 10M 20M 50M}"
SAMPLE_DOCS="${SAMPLE_DOCS:-10000}"

cd "${SLURM_SUBMIT_DIR:-.}"
source /apps/local/anaconda3/etc/profile.d/conda.sh
conda activate sea-rater
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
[ -f .env ] && { set -a; source .env; set +a; }   # HF_TOKEN (the Gemma tokenizer for distinct-n is gated)
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

SET_ARGS=(); for S in $SETS; do SET_ARGS+=(--set "$S"); done
echo "=== $(date '+%F %T') features: ${SETS:-default sets}, budgets $BUDGETS -> $OUT_DIR ==="
python -m src.train_gpt2_from_scratch.analyze_selection features --out-dir "$OUT_DIR" "${SET_ARGS[@]}" \
  --budgets $BUDGETS --sample-docs "$SAMPLE_DOCS" --workers "${SLURM_CPUS_PER_TASK:-8}"
echo "=== $(date '+%F %T') report ==="
python -m src.train_gpt2_from_scratch.analyze_selection report --out-dir "$OUT_DIR"
echo "Done: $OUT_DIR/report.md"
