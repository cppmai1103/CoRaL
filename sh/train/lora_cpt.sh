#!/bin/bash

# SLURM OPTIONS
#SBATCH --partition=long
#SBATCH --time=4:00:00
#SBATCH --job-name=lora-cpt
#SBATCH --error=job-%j.err
#SBATCH --output=job-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --mem=32GB
#SBATCH --gres=gpu:1
#SBATCH --qos=gpu-12

set -eo pipefail

# Continued pretraining of google/gemma-3-270m with LoRA on one 20M selection (same documents as the GPT-2 runs),
# or, with METHOD=base, evaluation of the untrained pretrained model (the reference for every LoRA run).
# See src/train_gpt2_from_scratch/continue_pretrain_lora.py. Output: checkpoints/lora_cpt/gemma-3-270m/<run>/
# (results.json/summary.md with validation/test loss, adapter/, final/ = merged model + tokenizer).
# Gemma is gated: HF_TOKEN comes from the gitignored project-root .env.
#
# Run: METHOD=avg4_20M sbatch sh/train/lora_cpt.sh        (random_20M, edu_20M, avg4_20M, avg5_20M)
#      METHOD=base sbatch sh/train/lora_cpt.sh            (no training)
#      all of them + evaluations: bash sh/pipelines/submit_lora_cpt.sh
# Other base model / LoRA size: MODEL=... LORA_R=32 LORA_ALPHA=64 METHOD=... sbatch sh/train/lora_cpt.sh
# CUDA out of memory: MICRO_BATCH_SIZE=2 (same 32 sequences per step) or GRADIENT_CHECKPOINTING=1.
# A smaller budget from a larger nested selection (its first part, as prepare_data.py would have selected it), trained
# as its own run (shuffled, cosine): METHOD=avg5_50M_7languages BUDGET=10M POOL_DIR=data/pilot_corpus_7languages \
#   sbatch sh/train/lora_cpt.sh   -> checkpoints/lora_cpt/<model>/avg5_50M_7languages_budget10M_ep1_seed42/
# Quality-weighted loss (docs/05_loss.md) on another selection: LOSS_WEIGHTS=edu|cult|avg4|avg5 with TRAIN_DATA and
# SCORES_ROOT, e.g. METHOD=wavg5_50M_7languages LOSS_WEIGHTS=avg5 SCORES_ROOT=data/pilot_scores_7languages \
#   TRAIN_DATA=data/pilot_selected/random_50M_7languages/documents.csv POOL_DIR=data/pilot_corpus_7languages sbatch ...
# Weighted-loss runs can use several GPUs of the node (data parallel, same updates, ~N x faster):
#   NPROC=2 ... sbatch --gres=gpu:2 --mem=128G sh/train/lora_cpt.sh

METHOD="${METHOD:-random_20M}"
MODEL="${MODEL:-google/gemma-3-270m}"
EPOCHS="${EPOCHS:-1}"
SEED="${SEED:-42}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LR="${LR:-2e-4}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-4}"
BUDGET="${BUDGET:-}"                   # e.g. 10M (SeaLLM tokens per language); default: the whole selection
TRAIN_DATA="${TRAIN_DATA:-}"           # default data/pilot_selected/$METHOD/documents.csv
POOL_DIR="${POOL_DIR:-}"               # default data/pilot_corpus (validation/test documents)
SEQ_LEN="${SEQ_LEN:-}"                 # default 1024
WEIGHT_DECAY="${WEIGHT_DECAY:-}"       # default 0.0
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-}" # default 8; lower it with long sequences (Gemma's 262k-vocab logits)
LOSS_WEIGHTS="${LOSS_WEIGHTS:-}"       # default: ordinary unweighted loss
SCORES_ROOT="${SCORES_ROOT:-}"         # default data/pilot_scores (rater scores for LOSS_WEIGHTS)
NPROC="${NPROC:-1}"                    # GPUs for this run (>1: torchrun; ordinary training only, not LOSS_WEIGHTS)
SAVE_CHECKPOINTS="${SAVE_CHECKPOINTS:-}" # N: also save the model at N evenly spaced points (<run>/checkpoints/)
EVALS_PER_EPOCH="${EVALS_PER_EPOCH:-}"   # default 2; N+1 validates at the same steps as the checkpoints
ARGS=(--model "$MODEL" --epochs "$EPOCHS" --seed "$SEED" --lora-r "$LORA_R" --lora-alpha "$LORA_ALPHA" --lr "$LR"
      --micro-batch-size "$MICRO_BATCH_SIZE")
[ -n "$SEQ_LEN" ] && ARGS+=(--seq-len "$SEQ_LEN")
[ -n "$WEIGHT_DECAY" ] && ARGS+=(--weight-decay "$WEIGHT_DECAY")
[ -n "$EVAL_BATCH_SIZE" ] && ARGS+=(--eval-batch-size "$EVAL_BATCH_SIZE")
[ -n "$GRADIENT_CHECKPOINTING" ] && ARGS+=(--gradient-checkpointing)
[ -n "$BUDGET" ] && ARGS+=(--budget "$BUDGET")
[ -n "$TRAIN_DATA" ] && ARGS+=(--train-data "$TRAIN_DATA")
[ -n "$POOL_DIR" ] && ARGS+=(--pool-dir "$POOL_DIR")
[ -n "$LOSS_WEIGHTS" ] && ARGS+=(--loss-weights "$LOSS_WEIGHTS")
[ -n "$SCORES_ROOT" ] && ARGS+=(--scores-root "$SCORES_ROOT")
[ -n "$SAVE_CHECKPOINTS" ] && ARGS+=(--save-checkpoints "$SAVE_CHECKPOINTS")
[ -n "$EVALS_PER_EPOCH" ] && ARGS+=(--evals-per-epoch "$EVALS_PER_EPOCH")
if [ "$METHOD" = "base" ]; then ARGS+=(--eval-base-only); else ARGS+=(--method "$METHOD"); fi
ENVIRONMENT_NAME="sea-rater"

cd "$SLURM_SUBMIT_DIR"
echo "Working directory: $(pwd) | METHOD=$METHOD${BUDGET:+ | BUDGET=$BUDGET}${LOSS_WEIGHTS:+ | LOSS_WEIGHTS=$LOSS_WEIGHTS on $TRAIN_DATA} | MODEL=$MODEL | LoRA r=$LORA_R alpha=$LORA_ALPHA | LR=$LR | EPOCHS=$EPOCHS | SEED=$SEED"

source /apps/local/anaconda3/etc/profile.d/conda.sh
conda activate ${ENVIRONMENT_NAME}

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
set -a; source .env; set +a   # HF_TOKEN (gated model)
# Shared Hugging Face cache: the login shell's XDG_CACHE_HOME (/tmp/$USER/cache) is node-local, so compute nodes
# would not see a model prefetched there.
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

python -c "import peft" 2>/dev/null || pip install peft >/dev/null   # only when missing: lora_cpt_multi.sh runs several at once

nvidia-smi || true   # only informational; exits non-zero on some nodes (e.g. corrupted infoROM)
python -c "import torch, peft; print('torch', torch.__version__, '| peft', peft.__version__, '| cuda available:', torch.cuda.is_available())"
# Fail fast on a bad GPU instead of tokenising for an hour first: some nodes hand out GPUs the driver cannot reach
# (gpu-05, gpu-51), and without device isolation another job's process can already sit on the assigned GPU.
MIN_FREE_GIB="${MIN_FREE_GIB:-30}"
python - "$MIN_FREE_GIB" "$NPROC" <<'EOF'
import os, socket, sys, torch
where = f"{socket.gethostname()} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}"
if torch.cuda.device_count() < int(sys.argv[2]):
    sys.exit(f"ERROR: {torch.cuda.device_count()} usable GPU(s) on {where}, need {sys.argv[2]} -- resubmit with this node in --exclude")
for i in range(int(sys.argv[2])):
    free = torch.cuda.mem_get_info(i)[0] / 2**30
    print(f"GPU check: {where} #{i}, {free:.1f} GiB free", flush=True)
    if free < float(sys.argv[1]):
        sys.exit(f"ERROR: only {free:.1f} GiB free on {where} #{i} (another process is using it); need {sys.argv[1]} GiB")
EOF

if [ "$NPROC" -gt 1 ]; then
  torchrun --standalone --nproc_per_node "$NPROC" -m src.train_gpt2_from_scratch.continue_pretrain_lora "${ARGS[@]}" --device cuda
else
  python -m src.train_gpt2_from_scratch.continue_pretrain_lora "${ARGS[@]}" --device cuda
fi

echo "Done: METHOD=$METHOD"
