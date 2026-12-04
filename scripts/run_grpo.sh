#!/bin/bash
# ============================================================================
# GRPO Training Script
# ============================================================================
# Usage:
#   1. Fill in the path variables below (search for YOUR_*)
#   2. Activate your conda/venv environment
#   3. Run: bash scripts/run_grpo.sh
#
# Multi-node (e.g. Volcano Engine MLP platform):
#   The script auto-detects MLP_WORKER_* env vars for multi-node setup.
#   For single-node, set NNODES=1 and MASTER_ADDR=localhost.
# ============================================================================

set -euo pipefail

# ============================================================================
# Paths — fill these in before running
# ============================================================================

# Training data: glob pattern pointing to your JSON data files
TRAIN_DATA_JSONS="YOUR_DATA_JSON_PATH"          # e.g. /data/grpo_train/data.*.json

# Checkpoint to resume from (pre-trained or DPO-merged model)
RESUME_CKPT="YOUR_CHECKPOINT_PATH"              # e.g. /ckpts/pretrained.checkpoint

# Backbone LLM weights (Llama3.2 format)
BACKBONE_CKPT="YOUR_BACKBONE_CKPT_PATH"         # e.g. /ckpts/llama3_2_1B

# HeartCodec decoder checkpoint directory or Hugging Face model ID
AUDIO_TOKENIZER_CKPT="${AUDIO_TOKENIZER_CKPT:-HeartMuLa/HeartCodec-oss-20260123}"

# Experiment output directory
EXP_DIR="YOUR_EXP_OUTPUT_DIR"                   # e.g. /experiments/grpo_run1

# ============================================================================
# Distributed training config
# ============================================================================

# Single-node defaults (override with MLP env vars if available)
NPROC_PER_NODE=${MLP_WORKER_GPU:-2}
NNODES=${MLP_WORKER_NUM:-1}
MASTER_ADDR=${MLP_WORKER_0_HOST:-localhost}
MASTER_PORT=${MLP_WORKER_0_PORT:-29500}
NODE_RANK=${MLP_ROLE_INDEX:-0}

# ============================================================================
# Setup
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "${EXP_DIR}"

echo "=========================================="
echo "Arpeggio - GRPO Training"
echo "=========================================="
echo "Project root      : ${PROJECT_ROOT}"
echo "Train data        : ${TRAIN_DATA_JSONS}"
echo "Resume ckpt       : ${RESUME_CKPT}"
echo "Backbone ckpt     : ${BACKBONE_CKPT}"
echo "Audio tokenizer   : ${AUDIO_TOKENIZER_CKPT}"
echo "Exp dir           : ${EXP_DIR}"
echo "Nodes             : ${NNODES} x ${NPROC_PER_NODE} GPUs"
echo "=========================================="

# ============================================================================
# Launch training
# ============================================================================

python3 -m torch.distributed.run \
  --nproc_per_node "${NPROC_PER_NODE}" \
  --nnodes "${NNODES}" \
  --master_addr "${MASTER_ADDR}" \
  --master_port "${MASTER_PORT}" \
  --node_rank "${NODE_RANK}" \
  "${PROJECT_ROOT}/trainer/grpo_training_layered.py" \
  --train_data_jsons "${TRAIN_DATA_JSONS}" \
  --exp_dir "${EXP_DIR}" \
  --checkpoint_path "${BACKBONE_CKPT}" \
  --audio_tokenizer_path "${AUDIO_TOKENIZER_CKPT}" \
  --audio_tokenizer_version "heartcodec-oss" \
  --resume "${RESUME_CKPT}" \
  --decoder_flavor "llama-300M" \
  --backbone_flavor "llama-3B" \
  --n_epoch 1 \
  --num_generations 16 \
  --max_length 7000 \
  --min_length 100 \
  --batch_scale 10000 \
  --learning_rate 5e-5 \
  --audio_card 8197 \
  --empty_token 0 \
  --pad_token 8192 \
  --semantic_eos 8193 \
  --text_empty_token 0 \
  --text_pad_token 128002 \
  --parallel_number 9 \
  --cfg_dropout_prob 0.02 \
  --grad_accum 4 \
  --print_freq 50 \
  --grad_clip 1.0 \
  --tf_noise_ratio 0.01 \
  --grpo_beta 0.0 \
  --save_interval 80 \
  --grpo_max_new_tokens 3000 \
  --grpo_beta_groups "0.02" \
  --layer_groups "0/1-3/4-7" \
  --ntp_noise_weight 0.25 \
  --mixed_precision bf16 \
  --data_parallel fsdp \
  --seed 42 \
  2>&1 | tee "${EXP_DIR}/train.log"

echo "Training complete. Outputs in: ${EXP_DIR}"
