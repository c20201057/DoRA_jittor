# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

# Usage: bash llama_7B_Dora_eval.sh <lora_weights_path> <gpu_id>
# Example: bash llama_7B_Dora_eval.sh ./finetuned_result/dora_r32 0
#
# All commonsense answers are <=6 tokens ("the correct answer is answer1"),
# so max_new_tokens=8 gives sufficient margin while saving ~75% generation time.

CUDA_VISIBLE_DEVICES=$2 python commonsense_evaluate.py \
    --model LLaMA-7B \
    --adapter DoRA \
    --dataset boolq \
    --base_model '/root/autodl-tmp/models/llama-7b-hf' \
    --batch_size 1 \
    --max_new_tokens 8 \
    --lora_weights $1|tee -a $1/boolq.txt

CUDA_VISIBLE_DEVICES=$2 python commonsense_evaluate.py \
    --model LLaMA-7B \
    --adapter DoRA \
    --dataset piqa \
    --base_model '/root/autodl-tmp/models/llama-7b-hf' \
    --batch_size 1 \
    --max_new_tokens 8 \
    --lora_weights $1|tee -a $1/piqa.txt

CUDA_VISIBLE_DEVICES=$2 python commonsense_evaluate.py \
    --model LLaMA-7B \
    --adapter DoRA \
    --dataset social_i_qa \
    --base_model '/root/autodl-tmp/models/llama-7b-hf' \
    --batch_size 1 \
    --max_new_tokens 8 \
    --lora_weights $1|tee -a $1/social_i_qa.txt

CUDA_VISIBLE_DEVICES=$2 python commonsense_evaluate.py \
    --model LLaMA-7B \
    --adapter DoRA \
    --dataset hellaswag \
    --base_model '/root/autodl-tmp/models/llama-7b-hf' \
    --batch_size 1 \
    --max_new_tokens 8 \
    --lora_weights $1|tee -a $1/hellaswag.txt

CUDA_VISIBLE_DEVICES=$2 python commonsense_evaluate.py \
    --model LLaMA-7B \
    --adapter DoRA \
    --dataset winogrande \
    --base_model '/root/autodl-tmp/models/llama-7b-hf' \
    --batch_size 1 \
    --max_new_tokens 8 \
    --lora_weights $1|tee -a $1/winogrande.txt

CUDA_VISIBLE_DEVICES=$2 python commonsense_evaluate.py \
    --model LLaMA-7B \
    --adapter DoRA \
    --dataset ARC-Challenge \
    --base_model '/root/autodl-tmp/models/llama-7b-hf' \
    --batch_size 1 \
    --max_new_tokens 8 \
    --lora_weights $1|tee -a $1/ARC-Challenge.txt

CUDA_VISIBLE_DEVICES=$2 python commonsense_evaluate.py \
    --model LLaMA-7B \
    --adapter DoRA \
    --dataset ARC-Easy \
    --base_model '/root/autodl-tmp/models/llama-7b-hf' \
    --batch_size 1 \
    --max_new_tokens 8 \
    --lora_weights $1|tee -a $1/ARC-Easy.txt

CUDA_VISIBLE_DEVICES=$2 python commonsense_evaluate.py \
    --model LLaMA-7B \
    --adapter DoRA \
    --dataset openbookqa \
    --base_model '/root/autodl-tmp/models/llama-7b-hf' \
    --batch_size 1 \
    --max_new_tokens 8 \
    --lora_weights $1|tee -a $1/openbookqa.txt
