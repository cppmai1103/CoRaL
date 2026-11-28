#!/bin/bash

# SLURM OPTIONS
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --time=4:00:00
#SBATCH --job-name=select-rr
#SBATCH --error=job-%j.err
#SBATCH --output=job-%j.out
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB

set -eo pipefail

# Round-robin selection over some rater dimensions (prepare_data.py --method round-robin), then, when REFERENCE is
# given, a check that it holds the same documents per language as the run that reported results on it
# (check_selection.py; a mismatch fails the job, so jobs submitted with --dependency=afterok on it never start).
# Used by sh/pipelines/submit_budget_curve.sh to recreate rr4 (ERPC).
#
#   OUT=data/pilot_selected/rr4_50M_7languages_olmo TOKENIZER=allenai/OLMo-1B-hf \
#   DIMS="educational_value professionalism reasoning cleanliness" \
#   REFERENCE=checkpoints/lora_cpt/OLMo-1B-hf/rr4_50M_7languages_ep1_seed42/results.json sbatch sh/rater/select_round_robin.sh

OUT="${OUT:?OUT (output selection folder) is required}"
TOKENIZER="${TOKENIZER:?TOKENIZER (whose tokens count the budget) is required}"
DIMS="${DIMS:-educational_value professionalism reasoning cleanliness cultural_nuances}"   # ranking order
POOL_DIR="${POOL_DIR:-data/pilot_corpus_7languages}"
SCORES_ROOT="${SCORES_ROOT:-data/pilot_scores_7languages}"
PER_DIMENSION="${PER_DIMENSION:-5}"
TARGET_TOKENS="${TARGET_TOKENS:-50000000}"
REFERENCE="${REFERENCE:-}"                 # results.json of the run trained on this selection
ALLOW_MISSING_REFERENCE="${ALLOW_MISSING_REFERENCE:-0}"
LOWEST_FIRST="${LOWEST_FIRST:-0}"         # 1: rank every dimension worst-first (the worst-ERPC ablation)

cd "${SLURM_SUBMIT_DIR:-.}"
source /apps/local/anaconda3/etc/profile.d/conda.sh
conda activate sea-rater
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
[ -f .env ] && { set -a; source .env; set +a; }   # HF_TOKEN (gated tokenizers)
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

SCORE_DIRS=(); for D in $DIMS; do SCORE_DIRS+=("$SCORES_ROOT/${D}_mean"); done
echo "=== round-robin$([ "$LOWEST_FIRST" = 1 ] && echo " (LOWEST first)") over: $DIMS ($PER_DIMENSION per dimension per round), $TARGET_TOKENS $TOKENIZER tokens per language -> $OUT ==="
python -m src.train_gpt2_from_scratch.prepare_data --method round-robin --pool-dir "$POOL_DIR" \
  --scores-dirs "${SCORE_DIRS[@]}" --per-dimension "$PER_DIMENSION" --output-dir "$OUT" \
  --tokenizer "$TOKENIZER" --select-by tokens --target-tokens "$TARGET_TOKENS" \
  $([ "$LOWEST_FIRST" = 1 ] && echo --lowest-first)

if [ -n "$REFERENCE" ]; then
  FLAG=(); [ "$ALLOW_MISSING_REFERENCE" = 1 ] && FLAG=(--allow-missing-reference)
  python -m src.train_gpt2_from_scratch.check_selection --selection "$OUT/documents.csv" --reference "$REFERENCE" "${FLAG[@]}"
fi
echo "Done: $OUT"
