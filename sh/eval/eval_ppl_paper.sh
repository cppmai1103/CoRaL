#!/bin/bash

# SLURM OPTIONS
#SBATCH --partition=long
#SBATCH --qos=gpu-12
#SBATCH --time=12:00:00
#SBATCH --job-name=ppl-paper
#SBATCH --error=job-%j.err
#SBATCH --output=job-%j.out
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
#SBATCH --gres=gpu:1

set -eo pipefail

# Held-out perplexity with the paper's setting (Tables 1, 2, 12): Wikipedia (1,000 eligible articles per language, none
# in the training pool), FLORES+ Wikibooks, NTREX-128 and eBible, scored by eval_wiki_sib200.py exactly as the paper's
# runs were (pretrained-model path: the model's BOS first, 2,048-token windows, stride 1,024, bf16), with the held-out
# text normalized like the training data (--normalize-text: zero-width spaces removed, NTREX Burmese Zawgyi -> Unicode).
# Every model of one job is scored on the same normalized text. Data must be prepared first (--prepare-only, login node;
# sh/pipelines/submit_budget_eval.sh does it).
#
#   MODELS="google/gemma-3-1b-pt checkpoints/lora_cpt/gemma-3-1b-pt/<run>/final ..." sbatch sh/eval/eval_ppl_paper.sh
#   -> <run>/$OUT_NAME/ per LoRA run, checkpoints/hub_models/<name>/$OUT_NAME/ for a Hub model; $COMPARISON_FILE
# A run whose final/ model is missing (e.g. its training failed) is skipped with a warning, so the job can be submitted
# with --dependency=afterany on the training jobs.

MODELS="${MODELS:?MODELS (Hub ids and/or <run>/final folders) is required}"
DATASETS="${DATASETS:-wikipedia flores_wikibooks ntrex bible}"
OUT_NAME="${OUT_NAME:-ppl_paper}"
COMPARISON_FILE="${COMPARISON_FILE:-}"
POOL_DIR="${POOL_DIR:-data/pilot_corpus_7languages}"

cd "${SLURM_SUBMIT_DIR:-.}"
source /apps/local/anaconda3/etc/profile.d/conda.sh
conda activate sea-rater
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
[ -f .env ] && { set -a; source .env; set +a; }   # HF_TOKEN (Gemma, FLORES+ are gated)
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

KEEP=()
for M in $MODELS; do
  if [[ "$M" == */final ]] && [ ! -f "$M/config.json" ]; then echo "WARNING: $M missing (training failed?), skipped" >&2
  else KEEP+=("$M"); fi
done
[ ${#KEEP[@]} -gt 0 ] || { echo "ERROR: no model to score" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv || true
echo "=== $(date '+%F %T') scoring ${#KEEP[@]} models on: $DATASETS (normalized) ==="
python -m src.train_gpt2_from_scratch.eval_wiki_sib200 --datasets $DATASETS --pilot-corpus-dir "$POOL_DIR" \
  --normalize-text --model "${KEEP[@]}" --out-name "$OUT_NAME" \
  ${COMPARISON_FILE:+--comparison-file "$COMPARISON_FILE"} --no-progress --device cuda

# Optional: the paper-style tables over every scored run (also runs of earlier jobs), e.g.
#   TABLE_RUNS="base=checkpoints/hub_models/OLMo-1B-hf|random 5M=checkpoints/lora_cpt/OLMo-1B-hf/<run>|..."
#   TABLE_OUTPUT=checkpoints/lora_cpt/OLMo-1B-hf/budget_curve_ppl.md TABLE_PAPER_MODEL=olmo
# Runs without results (e.g. failed training) are left out with a warning.
if [ -n "${TABLE_OUTPUT:-}" ]; then
  ARGS=()
  IFS='|' read -ra SPECS <<< "$TABLE_RUNS"
  for S in "${SPECS[@]}"; do
    if [ -f "${S#*=}/$OUT_NAME/results.json" ]; then ARGS+=(--run "$S"); else echo "WARNING: no results for ${S%%=*}, left out of the table" >&2; fi
  done
  python -m src.train_gpt2_from_scratch.paper_ppl_tables "${ARGS[@]}" --out-name "$OUT_NAME" --output "$TABLE_OUTPUT" \
    ${TABLE_PAPER_MODEL:+--paper-model "$TABLE_PAPER_MODEL"} --title "${TABLE_TITLE:-Held-out perplexity}"
fi
# Optional: mean +- std over training seeds (seed_ppl_tables.py), e.g.
#   SEED_TABLE_BASE=checkpoints/hub_models/OLMo-1B-hf SEED_TABLE_OUTPUT=checkpoints/lora_cpt/OLMo-1B-hf/seeds_10M_ppl.md
#   SEED_TABLE_METHODS="random=<run seed42>,<run seed43>,<run seed44>|rr4=..." SEED_TABLE_REFERENCE=random
if [ -n "${SEED_TABLE_OUTPUT:-}" ]; then
  ARGS=()
  IFS='|' read -ra SPECS <<< "$SEED_TABLE_METHODS"
  for S in "${SPECS[@]}"; do ARGS+=(--method "$S"); done
  python -m src.train_gpt2_from_scratch.seed_ppl_tables --base "$SEED_TABLE_BASE" "${ARGS[@]}" --out-name "$OUT_NAME" \
    ${SEED_TABLE_REFERENCE:+--reference "$SEED_TABLE_REFERENCE"} --output "$SEED_TABLE_OUTPUT" \
    --title "${SEED_TABLE_TITLE:-Held-out perplexity over training seeds}"
fi
echo "Done $(date '+%F %T')"
