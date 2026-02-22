# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LORA_R="${1:-32}"
LORA_ALPHA="${2:-64}"
OUTPUT_DIR="${3:-${SCRIPT_DIR}/finetuned_result/dora_r${LORA_R}_jittor}"
GPU_ID="${4:-0}"
# Align with PyTorch script by default.
# If you want strict parity in effective step behavior, set MICRO_BATCH_SIZE=16.
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-2}"

HF_HOME="${SCRIPT_DIR}/hf_cache" \
HF_DATASETS_CACHE="${SCRIPT_DIR}/hf_cache/datasets" \
TRANSFORMERS_CACHE="${SCRIPT_DIR}/hf_cache/transformers" \
HF_HUB_CACHE="${SCRIPT_DIR}/hf_cache/hub" \
CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONUNBUFFERED=1 log_v=0 python "${SCRIPT_DIR}/finetune.py" \
    --base_model '/root/autodl-tmp/models/llama-7b-hf' \
    --data_path "${SCRIPT_DIR}/commonsense_170k.json" \
    --output_dir "${OUTPUT_DIR}" \
    --batch_size 16 --micro_batch_size "${MICRO_BATCH_SIZE}" --num_epochs 3 \
    --learning_rate 2e-4 --cutoff_len 256 --val_set_size 120 \
    --eval_step 80 --save_step 0 --adapter_name dora \
    --target_modules '["q_proj", "k_proj", "v_proj", "up_proj", "down_proj"]' \
    --lora_r "${LORA_R}" --lora_alpha "${LORA_ALPHA}" --use_gradient_checkpointing \
    --loss_backward_mode autograd --init_loss_scale 4096 --max_loss_scale 1024 --min_loss_scale 2 \
    --exact_rmsnorm_grad True --exact_swiglu_grad True \
    --metrics_log_file loss_metrics.csv \
    --tokenized_cache_root "${SCRIPT_DIR}/tokenized_cache" \
    --hf_cache_dir "${SCRIPT_DIR}/hf_cache"
