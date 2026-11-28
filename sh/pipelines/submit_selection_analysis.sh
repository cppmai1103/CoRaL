#!/bin/bash

# Direct analysis of the training data (reviewers): for Gemma-3-1B and OLMo-1B, random vs ERPC (rr4) vs E (edu) vs
# ERPC+CN (rr5) at 5M/10M/20M/50M tokens per language -- exactly each run's documents (the budget prefix of the 50M
# selection) -- on length, noise, non-alphabetic share, n-gram diversity and overlap with random. 1 CPU job:
# sh/analysis/selection_features.sh -> data/selection_analysis_budgets/report.md
#
# Run from the project root, on the login node:  bash sh/pipelines/submit_selection_analysis.sh
# Print the job only: DRY_RUN=1 bash ...
# Other sets/budgets: SETS="gemma:E=data/pilot_selected/edu_50M_7languages ..." BUDGETS="10M 50M" bash ...

set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export OUT_DIR="${OUT_DIR:-data/selection_analysis_budgets}" SETS="${SETS:-}" BUDGETS="${BUDGETS:-5M 10M 20M 50M}"
export SAMPLE_DOCS="${SAMPLE_DOCS:-10000}"
if [ "${DRY_RUN:-0}" = 1 ]; then echo "[dry run] sbatch sh/analysis/selection_features.sh (OUT_DIR=$OUT_DIR BUDGETS=$BUDGETS)"; exit 0; fi
J=$(sbatch --parsable sh/analysis/selection_features.sh)
echo "features : job $J -> $OUT_DIR/report.md"
echo "Check progress: squeue -u $USER"
