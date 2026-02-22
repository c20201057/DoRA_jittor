# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

# ============================================================================
# JITTOR VERSION - Converted from PyTorch
# Replaces transformers.Trainer with custom Jittor training loop
# ============================================================================

import os
import sys
import json
import hashlib
import random
import time
from typing import List, Optional, Union

import numpy as np
import fire
os.environ["log_v"] = "-1"
os.environ["log_silent"] = "1"
import jittor as jt
jt.flags.use_cuda = 1

from datasets import load_dataset, load_from_disk, DatasetDict

# Always resolve local dependencies relative to this script, not cwd.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PEFT_SRC_DIR = os.path.join(SCRIPT_DIR, "peft", "src")
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if PEFT_SRC_DIR not in sys.path:
    sys.path.insert(0, PEFT_SRC_DIR)

import peft as peft_pkg  # noqa: E402
import jittor_llama as jittor_llama_pkg  # noqa: E402
from peft import (  # noqa: E402
    DoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    prepare_model_for_int8_training,
    set_peft_model_state_dict,
)
from transformers import AutoTokenizer, LlamaTokenizer  # noqa: F402
from jittor_llama import load_llama_from_hf  # noqa: F402


def clean_cli_str(value):
    """Normalize CLI strings (strip spaces and accidental NBSP)."""
    if value is None:
        return ""
    if not isinstance(value, str):
        return str(value)
    return value.replace("\xa0", " ").strip()


def parse_cli_bool(value, name):
    """Robust bool parser for python-fire, which may pass strings."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    s = clean_cli_str(value).lower()
    if s in ("1", "true", "t", "yes", "y", "on"):
        return True
    if s in ("0", "false", "f", "no", "n", "off", ""):
        return False
    raise ValueError(f"{name} must be bool-like, got: {value!r}")


def parse_cli_int(value, name):
    """Robust int parser for python-fire."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    s = clean_cli_str(value)
    try:
        return int(s)
    except Exception as e:
        raise ValueError(f"{name} must be int-like, got: {value!r}") from e


def parse_cli_float(value, name):
    """Robust float parser for python-fire."""
    if isinstance(value, bool):
        return float(int(value))
    if isinstance(value, (int, float)):
        return float(value)
    s = clean_cli_str(value)
    try:
        return float(s)
    except Exception as e:
        raise ValueError(f"{name} must be float-like, got: {value!r}") from e


def set_nested_attr(root, dotted_name, value):
    """Set attribute by dotted path, e.g. layers.0.self_attn.q_proj.weight."""
    parts = dotted_name.split(".")
    obj = root
    for part in parts[:-1]:
        obj = getattr(obj, part)
    setattr(obj, parts[-1], value)


def set_runtime_loss_knobs(model, loss_backward_mode=None, surrogate_grad_scale=None):
    """Propagate runtime loss-mode knobs through PEFT wrapper layers."""
    if loss_backward_mode is not None:
        setattr(model, "loss_backward_mode", loss_backward_mode)
    if surrogate_grad_scale is not None:
        setattr(model, "surrogate_grad_scale", float(surrogate_grad_scale))

    if hasattr(model, "base_model"):
        if loss_backward_mode is not None:
            setattr(model.base_model, "loss_backward_mode", loss_backward_mode)
        if surrogate_grad_scale is not None:
            setattr(model.base_model, "surrogate_grad_scale", float(surrogate_grad_scale))
        if hasattr(model.base_model, "model"):
            if loss_backward_mode is not None:
                setattr(model.base_model.model, "loss_backward_mode", loss_backward_mode)
            if surrogate_grad_scale is not None:
                setattr(model.base_model.model, "surrogate_grad_scale", float(surrogate_grad_scale))


def enforce_trainable_start_grad(model):
    """Ensure every requires_grad parameter is truly gradient-enabled in Jittor."""
    fixed = 0
    for pname, p in model.named_parameters():
        if p.requires_grad and p.is_stop_grad():
            p.start_grad()
            fixed += 1
    return fixed


def collate_batch(batch, pad_token_id=0, pad_to_multiple_of=8):
    """Collate tokenized samples into a padded batch (replaces DataCollatorForSeq2Seq)."""
    input_ids_list = [item['input_ids'] for item in batch]
    labels_list = [item['labels'] for item in batch]
    attention_mask_list = [item.get('attention_mask', [1] * len(item['input_ids'])) for item in batch]
    # Shifted-CE valid token count: labels[..., 1:] != -100
    # Kept for potential diagnostics; no longer used in grad normalization
    # since CE reduction is now MEAN inside the model.
    valid_tokens = 0
    for lbls in labels_list:
        if len(lbls) <= 1:
            continue
        valid_tokens += sum(1 for t in lbls[1:] if t != -100)

    max_len = max(len(ids) for ids in input_ids_list)
    if pad_to_multiple_of > 0:
        max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of

    padded_input_ids = []
    padded_labels = []
    padded_masks = []
    for ids, lbls, mask in zip(input_ids_list, labels_list, attention_mask_list):
        pad_len = max_len - len(ids)
        padded_input_ids.append(ids + [pad_token_id] * pad_len)
        padded_labels.append(lbls + [-100] * pad_len)
        padded_masks.append(mask + [0] * pad_len)

    return {
        'input_ids': jt.array(padded_input_ids),
        'labels': jt.array(padded_labels),
        'attention_mask': jt.array(padded_masks, dtype='float16'),
        'valid_tokens': int(max(1, valid_tokens)),
    }


def get_lr(current_step, warmup_steps, total_steps, base_lr):
    """Linear warmup + linear decay schedule (HuggingFace Trainer default)."""
    step = min(current_step, total_steps)
    if step <= warmup_steps:
        return base_lr * step / max(1, warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    return base_lr * max(0.0, (total_steps - step) / decay_steps)


def scalar_var(var):
    """Extract python float from a Jittor scalar/shape-[1] var safely."""
    if var is None:
        return 0.0
    try:
        return float(var.item())
    except Exception:
        value = np.asarray(var.numpy())
        return float(value.reshape(-1)[0])


def get_optimizer_grads(optimizer):
    grads = []
    for pg in optimizer.param_groups:
        pg_grads = pg.get("grads", None)
        if pg_grads is None:
            continue
        for p, g in zip(pg["params"], pg_grads):
            if not p.is_stop_grad():
                grads.append(g)
    return grads


def unscale_grads(grads, scale):
    inv = 1.0 / max(scale, 1e-12)
    for g in grads:
        g.update(g * inv)


def clip_grads(grads, max_grad_norm):
    if not grads:
        return 0.0, 1.0, False
    total_sq = None
    for g in grads:
        g_sq = (g.float32() * g.float32()).sum()
        total_sq = g_sq if total_sq is None else (total_sq + g_sq)
    total_norm = float(jt.sqrt(total_sq).item())
    if not np.isfinite(total_norm):
        return total_norm, 1.0, True
    clip_coef = min(1.0, max_grad_norm / (total_norm + 1e-6))
    if clip_coef < 1.0:
        for g in grads:
            g.update(g * clip_coef)
    return total_norm, clip_coef, False


def grad_norm_value(grads):
    if not grads:
        return 0.0
    total_sq = None
    for g in grads:
        g_sq = (g.float32() * g.float32()).sum()
        total_sq = g_sq if total_sq is None else (total_sq + g_sq)
    return float(jt.sqrt(total_sq).item())


def build_magnitude_sentinels(named_params, max_items=3):
    sentinels = []
    for name, p in named_params[:max_items]:
        with jt.no_grad():
            init_abs_mean = scalar_var(jt.abs(p.float32()).mean())
        sentinels.append({
            "name": name,
            "param": p,
            "init_abs_mean": max(init_abs_mean, 1e-12),
        })
    return sentinels


def collect_magnitude_sentinel_stats(sentinels):
    stats = []
    for item in sentinels:
        p = item["param"].float32()
        cur_abs_mean = scalar_var(jt.abs(p).mean())
        cur_min = scalar_var(p.min())
        cur_max = scalar_var(p.max())
        stats.append({
            "name": item["name"],
            "abs_mean": cur_abs_mean,
            "min": cur_min,
            "max": cur_max,
            "ratio": cur_abs_mean / item["init_abs_mean"],
        })
    return stats


def build_dora_magnitude_bounds(named_params, min_value, min_ratio, max_ratio):
    if not named_params:
        return []
    min_ratio = max(0.0, float(min_ratio))
    has_max = float(max_ratio) > 0.0
    bounds = []
    with jt.no_grad():
        floor = jt.array([float(max(0.0, min_value))]).float32().stop_grad()
        for name, p in named_params:
            init_mag = p.float32()
            lower = jt.maximum(init_mag * min_ratio, floor).stop_grad()
            upper = None
            if has_max:
                upper = jt.maximum(init_mag * float(max_ratio), lower).stop_grad()
            bounds.append((name, p, lower, upper))
    return bounds


def clamp_dora_magnitude_params(magnitude_bounds):
    if not magnitude_bounds:
        return
    with jt.no_grad():
        for _, p, lower, upper in magnitude_bounds:
            p_f32 = p.float32()
            p_f32 = jt.maximum(p_f32, lower)
            if upper is not None:
                p_f32 = jt.minimum(p_f32, upper)
            p.update(p_f32.cast(p.dtype))
            p.start_grad()


def build_tokenized_cache_key(
        data_path,
        base_model,
        cutoff_len,
        train_on_inputs,
        val_set_size,
        split_seed,
        train_fingerprint,
):
    cache_spec = {
        "cache_version": 1,
        "data_path": str(data_path),
        "base_model": str(base_model),
        "cutoff_len": int(cutoff_len),
        "train_on_inputs": bool(train_on_inputs),
        "val_set_size": int(val_set_size),
        "split_seed": int(split_seed),
        "train_fingerprint": str(train_fingerprint),
        "prompt_template_version": "alpaca_v1",
    }
    if os.path.isfile(data_path):
        st = os.stat(data_path)
        cache_spec["data_file_abs"] = os.path.abspath(data_path)
        cache_spec["data_file_size"] = int(st.st_size)
        cache_spec["data_file_mtime_ns"] = int(st.st_mtime_ns)

    spec_str = json.dumps(cache_spec, sort_keys=True, ensure_ascii=True)
    cache_key = hashlib.sha1(spec_str.encode("utf-8")).hexdigest()[:16]
    return cache_key, cache_spec


@jt.no_grad()
def evaluate_model(model, val_data, micro_batch_size, pad_token_id=0):
    model.eval()
    total_loss = 0.0
    total_steps = 0
    indices = list(range(len(val_data)))

    for i in range(0, len(indices), micro_batch_size):
        batch_idx = indices[i:i + micro_batch_size]
        batch = [val_data[j] for j in batch_idx]
        collated = collate_batch(batch, pad_token_id=pad_token_id)

        outputs = model(
            input_ids=collated['input_ids'],
            labels=collated['labels'],
            attention_mask=collated['attention_mask'],
            return_real_loss=True,
        )
        if outputs.real_loss_value is not None:
            jt.sync_all()
            total_loss += scalar_var(outputs.real_loss_value)
        else:
            total_loss += scalar_var(outputs.loss)
        total_steps += 1

    model.train()
    return total_loss / max(1, total_steps)


def train(
        base_model: str = "", 
        data_path: str = "yahma/alpaca-cleaned",
        output_dir: str = "./lora-alpaca",
        adapter_name: str = "dora",
        load_8bit: bool = False,
        batch_size: int = 128,
        micro_batch_size: int = 4,
        num_epochs: int = 3,
        max_steps: int = 0,
        learning_rate: float = 3e-4,
        weight_decay: float = 0.0,
        warmup_steps: int = 100,
        max_grad_norm: float = 1.0,
        cutoff_len: int = 256,
        val_set_size: int = 2000,
        use_gradient_checkpointing: bool = False,
        logging_steps: int = 10,
        eval_step: int = 200,
        save_step: int = 200,
        metrics_log_file: str = "loss_metrics.csv",
        surrogate_grad_scale: float = 1.0,
        loss_backward_mode: str = "surrogate",
        init_loss_scale: float = 32.0,
        max_loss_scale: float = 1024.0,
        min_loss_scale: float = 2.0,
        loss_scale_growth_interval: int = 200,
        autograd_fallback_to_surrogate: bool = True,
        autograd_fallback_patience: int = 2,
        autograd_fallback_surrogate_grad_scale: float = 8.0,
        autograd_fallback_min_grad_norm: float = 1e-3,
        autograd_fallback_loss_threshold: float = 9.0,
        debug_dora_stats: bool = False,
        tokenizer_padding_side: str = "left",
        exact_rmsnorm_grad: bool = False,
        exact_swiglu_grad: bool = False,
        tokenized_cache_root: str = "./.tokenized_cache",
        overwrite_tokenized_cache: bool = False,
        hf_cache_dir: str = "",
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        lora_target_modules: List[str] = None,
        bottleneck_size: int = 256,
        non_linearity: str = "tanh",
        adapter_dropout: float = 0.0,
        use_parallel_adapter: bool = False,
        use_adapterp: bool = False,
        target_modules: List[str] = None,
        dora_simple: bool = True,
        Wdecompose_target_modules: List[str] = None,
        scaling: Union[float, str] = 1.0,
        dora_direction_lr_ratio: float = 1.0,
        dora_magnitude_lr_ratio: float = 1.0,
        dora_magnitude_min: float = 1e-3,
        dora_magnitude_min_ratio: float = 0.0,
        dora_magnitude_max_ratio: float = 0.0,
        num_virtual_tokens: int = 30,
        train_on_inputs: bool = True,  
        group_by_length: bool = False, 
        wandb_project: str = "",
        wandb_run_name: str = "",
        wandb_watch: str = "",
        wandb_log_model: str = "",
        resume_from_checkpoint: str = None,
):
    print(
        f"Finetuning model with params:\n"
        f"base_model: {base_model}\n"
        f"data_path: {data_path}\n"
        f"output_dir: {output_dir}\n"
        f"batch_size: {batch_size}\n"
        f"micro_batch_size: {micro_batch_size}\n"
        f"num_epochs: {num_epochs}\n"
        f"max_steps: {max_steps}\n"
        f"learning_rate: {learning_rate}\n"
        f"warmup_steps: {warmup_steps}\n"
        f"max_grad_norm: {max_grad_norm}\n"
        f"cutoff_len: {cutoff_len}\n"
        f"val_set_size: {val_set_size}\n"
        f"use_gradient_checkpointing: {use_gradient_checkpointing}\n"
        f"logging_steps: {logging_steps}\n"
        f"save_step: {save_step}\n"
        f"metrics_log_file: {metrics_log_file}\n"
        f"surrogate_grad_scale: {surrogate_grad_scale}\n"
        f"loss_backward_mode: {loss_backward_mode}\n"
        f"init_loss_scale: {init_loss_scale}\n"
        f"max_loss_scale: {max_loss_scale}\n"
        f"min_loss_scale: {min_loss_scale}\n"
        f"loss_scale_growth_interval: {loss_scale_growth_interval}\n"
        f"autograd_fallback_to_surrogate: {autograd_fallback_to_surrogate}\n"
        f"autograd_fallback_patience: {autograd_fallback_patience}\n"
        f"autograd_fallback_surrogate_grad_scale: {autograd_fallback_surrogate_grad_scale}\n"
        f"autograd_fallback_min_grad_norm: {autograd_fallback_min_grad_norm}\n"
        f"autograd_fallback_loss_threshold: {autograd_fallback_loss_threshold}\n"
        f"debug_dora_stats: {debug_dora_stats}\n"
        f"tokenizer_padding_side: {tokenizer_padding_side}\n"
        f"exact_rmsnorm_grad: {exact_rmsnorm_grad}\n"
        f"exact_swiglu_grad: {exact_swiglu_grad}\n"
        f"tokenized_cache_root: {tokenized_cache_root}\n"
        f"overwrite_tokenized_cache: {overwrite_tokenized_cache}\n"
        f"hf_cache_dir: {hf_cache_dir}\n"
        f"lora_r: {lora_r}\n"
        f"lora_alpha: {lora_alpha}\n"
        f"lora_dropout: {lora_dropout}\n"
        f"lora_target_modules: {lora_target_modules}\n"
        f"Wdecompose_target_modules: {Wdecompose_target_modules}\n"
        f"dora_simple: {dora_simple}\n"
        f"train_on_inputs: {train_on_inputs}\n"
        f"scaling: {scaling}\n"
        f"dora_direction_lr_ratio: {dora_direction_lr_ratio}\n"
        f"dora_magnitude_lr_ratio: {dora_magnitude_lr_ratio}\n"
        f"dora_magnitude_min: {dora_magnitude_min}\n"
        f"dora_magnitude_min_ratio: {dora_magnitude_min_ratio}\n"
        f"dora_magnitude_max_ratio: {dora_magnitude_max_ratio}\n"
        f"adapter_name: {adapter_name}\n"
        f"target_modules: {target_modules}\n"
        f"resume_from_checkpoint: {resume_from_checkpoint}\n"
    )
    # Robustly coerce CLI values (python-fire may pass strings).
    base_model = clean_cli_str(base_model)
    data_path = clean_cli_str(data_path)
    output_dir = clean_cli_str(output_dir)
    adapter_name = clean_cli_str(adapter_name)
    metrics_log_file = clean_cli_str(metrics_log_file)
    tokenizer_padding_side = clean_cli_str(tokenizer_padding_side)
    tokenized_cache_root = clean_cli_str(tokenized_cache_root)
    hf_cache_dir = clean_cli_str(hf_cache_dir)
    resume_from_checkpoint = clean_cli_str(resume_from_checkpoint) if resume_from_checkpoint else None
    loss_backward_mode = clean_cli_str(loss_backward_mode).lower()

    load_8bit = parse_cli_bool(load_8bit, "load_8bit")
    overwrite_tokenized_cache = parse_cli_bool(overwrite_tokenized_cache, "overwrite_tokenized_cache")
    dora_simple = parse_cli_bool(dora_simple, "dora_simple")
    use_gradient_checkpointing = parse_cli_bool(use_gradient_checkpointing, "use_gradient_checkpointing")
    train_on_inputs = parse_cli_bool(train_on_inputs, "train_on_inputs")
    group_by_length = parse_cli_bool(group_by_length, "group_by_length")
    exact_rmsnorm_grad = parse_cli_bool(exact_rmsnorm_grad, "exact_rmsnorm_grad")
    exact_swiglu_grad = parse_cli_bool(exact_swiglu_grad, "exact_swiglu_grad")
    autograd_fallback_to_surrogate = parse_cli_bool(
        autograd_fallback_to_surrogate, "autograd_fallback_to_surrogate"
    )
    debug_dora_stats = parse_cli_bool(debug_dora_stats, "debug_dora_stats")

    batch_size = parse_cli_int(batch_size, "batch_size")
    micro_batch_size = parse_cli_int(micro_batch_size, "micro_batch_size")
    num_epochs = parse_cli_int(num_epochs, "num_epochs")
    max_steps = parse_cli_int(max_steps, "max_steps")
    warmup_steps = parse_cli_int(warmup_steps, "warmup_steps")
    cutoff_len = parse_cli_int(cutoff_len, "cutoff_len")
    val_set_size = parse_cli_int(val_set_size, "val_set_size")
    logging_steps = parse_cli_int(logging_steps, "logging_steps")
    eval_step = parse_cli_int(eval_step, "eval_step")
    save_step = parse_cli_int(save_step, "save_step")
    loss_scale_growth_interval = parse_cli_int(loss_scale_growth_interval, "loss_scale_growth_interval")
    autograd_fallback_patience = parse_cli_int(autograd_fallback_patience, "autograd_fallback_patience")
    lora_r = parse_cli_int(lora_r, "lora_r")
    lora_alpha = parse_cli_int(lora_alpha, "lora_alpha")
    bottleneck_size = parse_cli_int(bottleneck_size, "bottleneck_size")
    num_virtual_tokens = parse_cli_int(num_virtual_tokens, "num_virtual_tokens")

    learning_rate = parse_cli_float(learning_rate, "learning_rate")
    weight_decay = parse_cli_float(weight_decay, "weight_decay")
    max_grad_norm = parse_cli_float(max_grad_norm, "max_grad_norm")
    surrogate_grad_scale = parse_cli_float(surrogate_grad_scale, "surrogate_grad_scale")
    init_loss_scale = parse_cli_float(init_loss_scale, "init_loss_scale")
    max_loss_scale = parse_cli_float(max_loss_scale, "max_loss_scale")
    min_loss_scale = parse_cli_float(min_loss_scale, "min_loss_scale")
    autograd_fallback_surrogate_grad_scale = parse_cli_float(
        autograd_fallback_surrogate_grad_scale, "autograd_fallback_surrogate_grad_scale"
    )
    autograd_fallback_min_grad_norm = parse_cli_float(
        autograd_fallback_min_grad_norm, "autograd_fallback_min_grad_norm"
    )
    autograd_fallback_loss_threshold = parse_cli_float(
        autograd_fallback_loss_threshold, "autograd_fallback_loss_threshold"
    )
    dora_direction_lr_ratio = parse_cli_float(dora_direction_lr_ratio, "dora_direction_lr_ratio")
    dora_magnitude_lr_ratio = parse_cli_float(dora_magnitude_lr_ratio, "dora_magnitude_lr_ratio")
    dora_magnitude_min = parse_cli_float(dora_magnitude_min, "dora_magnitude_min")
    dora_magnitude_min_ratio = parse_cli_float(dora_magnitude_min_ratio, "dora_magnitude_min_ratio")
    dora_magnitude_max_ratio = parse_cli_float(dora_magnitude_max_ratio, "dora_magnitude_max_ratio")
    lora_dropout = parse_cli_float(lora_dropout, "lora_dropout")
    adapter_dropout = parse_cli_float(adapter_dropout, "adapter_dropout")

    dora_direction_lr_ratio = max(0.0, dora_direction_lr_ratio)
    dora_magnitude_lr_ratio = max(0.0, dora_magnitude_lr_ratio)
    dora_magnitude_min = max(0.0, dora_magnitude_min)
    dora_magnitude_min_ratio = max(0.0, dora_magnitude_min_ratio)
    autograd_fallback_patience = max(1, autograd_fallback_patience)
    autograd_fallback_surrogate_grad_scale = max(1e-6, autograd_fallback_surrogate_grad_scale)
    autograd_fallback_min_grad_norm = max(0.0, autograd_fallback_min_grad_norm)
    max_steps = max(0, max_steps)
    save_step = max(0, save_step)
    if 0.0 < dora_magnitude_max_ratio < dora_magnitude_min_ratio:
        print(
            f"[dora] dora_magnitude_max_ratio={dora_magnitude_max_ratio:g} "
            f"< dora_magnitude_min_ratio={dora_magnitude_min_ratio:g}; "
            f"clamping max_ratio to {dora_magnitude_min_ratio:g}."
        )
        dora_magnitude_max_ratio = dora_magnitude_min_ratio

    if loss_backward_mode not in ("surrogate", "autograd"):
        raise ValueError(f"loss_backward_mode must be 'surrogate' or 'autograd', got: {loss_backward_mode}")

    # Autograd mode: keep loss-scale settings conservative and explicit.
    # Do not force aggressive upscaling here; it can mask true gradient-flow issues.
    if loss_backward_mode == "autograd":
        if init_loss_scale <= 0.0:
            print(f"[autograd] init_loss_scale={init_loss_scale:g} is invalid; using 1.")
            init_loss_scale = 1.0
        if max_loss_scale < init_loss_scale:
            new_max_loss_scale = init_loss_scale
            print(
                f"[autograd] max_loss_scale={max_loss_scale:g} < init_loss_scale={init_loss_scale:g}; "
                f"bumping to {new_max_loss_scale:g}."
            )
            max_loss_scale = new_max_loss_scale
        if init_loss_scale <= 1.0 and max_loss_scale <= 1.0:
            # max_loss_scale=1 disables underflow recovery in autograd mode.
            # Keep init value but allow zero-grad steps to increase the scale.
            max_loss_scale = 1024.0
            print(
                "[autograd] init/max loss scale are pinned at 1; "
                "enabling recovery by setting max_loss_scale=1024."
            )
        if loss_scale_growth_interval < 1:
            print(
                f"[autograd] loss_scale_growth_interval={loss_scale_growth_interval} is invalid; "
                f"using 1."
            )
            loss_scale_growth_interval = 1

    assert (
        base_model
    ), "Please specify a --base_model, e.g. --base_model='/path/to/llama-7b-hf'"
    assert adapter_name == "dora", (
        f"Only DoRA adapter is supported in Jittor version, got: {adapter_name}"
    )
    assert batch_size > 0 and micro_batch_size > 0, "batch_size and micro_batch_size must be > 0"
    assert batch_size % micro_batch_size == 0, (
        f"batch_size ({batch_size}) must be divisible by micro_batch_size ({micro_batch_size})"
    )

    gradient_accumulation_steps = batch_size // micro_batch_size
    resolved_hf_cache_dir = hf_cache_dir.strip() if hf_cache_dir else None
    if resolved_hf_cache_dir:
        os.makedirs(resolved_hf_cache_dir, exist_ok=True)

    # ========== Load model (Jittor LLaMA) ==========
    print(f"Loading Jittor LLaMA from {base_model}...")
    model = load_llama_from_hf(base_model)
    jt.sync_all()
    jt.gc()
    print(f"[diag] peft module path: {getattr(peft_pkg, '__file__', 'unknown')}")
    print(f"[diag] jittor_llama module path: {getattr(jittor_llama_pkg, '__file__', 'unknown')}")

    sample_target_name = None
    sample_target_module = None
    for module_name, module in model.named_modules():
        if module_name.endswith("q_proj"):
            sample_target_name = module_name
            sample_target_module = module
            break
    if sample_target_module is not None:
        sample_type = (
            f"{sample_target_module.__class__.__module__}."
            f"{sample_target_module.__class__.__name__}"
        )
        print(f"[diag] sample target module: {sample_target_name} -> {sample_type}")
        if sample_target_module.__class__.__module__.startswith("torch"):
            raise RuntimeError(
                "Detected torch module inside base model before DoRA injection. "
                "This run is mixing Torch and Jittor module trees. "
                "Please ensure this script imports local jittor_llama.py and local peft/src."
            )

    # ========== Load tokenizer ==========
    if "Llama-3" in base_model:
        print("Loading Llama-3 tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(base_model, cache_dir=resolved_hf_cache_dir)
    else:
        tokenizer = LlamaTokenizer.from_pretrained(base_model, cache_dir=resolved_hf_cache_dir)

    tokenizer.pad_token_id = (
        0  # unk. we want this to be different from the eos token
    )
    tokenizer_padding_side = tokenizer_padding_side.strip().lower()
    if tokenizer_padding_side not in ("left", "right"):
        raise ValueError(f"tokenizer_padding_side must be 'left' or 'right', got: {tokenizer_padding_side}")
    tokenizer.padding_side = tokenizer_padding_side

    def tokenize(prompt, add_eos_token=True):
        result = tokenizer(
            prompt,
            truncation=True,
            max_length=cutoff_len,
            padding=False,
            return_tensors=None,
        )
        if (
                result["input_ids"][-1] != tokenizer.eos_token_id
                and len(result["input_ids"]) < cutoff_len
                and add_eos_token
        ):
            result["input_ids"].append(tokenizer.eos_token_id)
            result["attention_mask"].append(1)

        result["labels"] = result["input_ids"].copy()
        return result

    def generate_and_tokenize_prompt(data_point):
        full_prompt = generate_prompt(data_point)
        tokenized_full_prompt = tokenize(full_prompt)
        if not train_on_inputs:
            user_prompt = generate_prompt({**data_point, "output": ""})
            tokenized_user_prompt = tokenize(user_prompt, add_eos_token=False)
            user_prompt_len = len(tokenized_user_prompt["input_ids"])

            tokenized_full_prompt["labels"] = [
                                                  -100
                                              ] * user_prompt_len + tokenized_full_prompt["labels"][
                                                                    user_prompt_len:
                                                                    ]
        return tokenized_full_prompt

    # ========== Freeze base model parameters ==========
    model = prepare_model_for_int8_training(model, use_gradient_checkpointing=use_gradient_checkpointing)

    # ========== Apply DoRA adapter ==========
    print("DoRA init")
    config = DoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        dora_simple=dora_simple,
        Wdecompose_target_modules=Wdecompose_target_modules
    )
    model = get_peft_model(model, config)

    # Propagate configurable surrogate gradient gain to the actual LM module.
    # For PEFT wrappers, execution usually happens on model.base_model.model.
    sgs = float(max(1e-6, surrogate_grad_scale))
    set_runtime_loss_knobs(
        model,
        loss_backward_mode=loss_backward_mode,
        surrogate_grad_scale=sgs,
    )
    print(f"Loss backward mode: {loss_backward_mode}")

    # ========== Load data ==========
    if data_path.endswith(".json"):
        data = load_dataset("json", data_files=data_path, cache_dir=resolved_hf_cache_dir)
    else:
        data = load_dataset(data_path, cache_dir=resolved_hf_cache_dir)

    # ========== Resume from checkpoint ==========
    if resume_from_checkpoint:
        checkpoint_name = os.path.join(
            resume_from_checkpoint, "adapter_model.bin"
        )
        if not os.path.exists(checkpoint_name):
            checkpoint_name = os.path.join(
                resume_from_checkpoint, "pytorch_model.bin"
            )
        if os.path.exists(checkpoint_name):
            print(f"Restarting from {checkpoint_name}")
            adapters_weights = jt.load(checkpoint_name)
            model = set_peft_model_state_dict(model, adapters_weights)
        else:
            print(f"Checkpoint {checkpoint_name} not found")

    # Configure optional exact-gradient paths in core LLaMA modules.
    use_exact_rms = bool(exact_rmsnorm_grad)
    use_exact_swiglu = bool(exact_swiglu_grad)
    setattr(model, "exact_rmsnorm_grad", use_exact_rms)
    setattr(model, "exact_swiglu_grad", use_exact_swiglu)
    if hasattr(model, "base_model"):
        setattr(model.base_model, "exact_rmsnorm_grad", use_exact_rms)
        setattr(model.base_model, "exact_swiglu_grad", use_exact_swiglu)
        if hasattr(model.base_model, "model"):
            setattr(model.base_model.model, "exact_rmsnorm_grad", use_exact_rms)
            setattr(model.base_model.model, "exact_swiglu_grad", use_exact_swiglu)

    llama_core = model
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        llama_core = model.base_model.model
    rms_count = 0
    mlp_count = 0
    for module in llama_core.modules():
        cname = module.__class__.__name__
        if cname == "LlamaRMSNorm":
            setattr(module, "exact_rmsnorm_grad", use_exact_rms)
            rms_count += 1
        elif cname == "LlamaMLP":
            setattr(module, "exact_swiglu_grad", use_exact_swiglu)
            mlp_count += 1
    print(
        f"Exact-grad config | rmsnorm={use_exact_rms} ({rms_count} modules) "
        f"| swiglu={use_exact_swiglu} ({mlp_count} modules)"
    )

    model.print_trainable_parameters()

    # ========== Prepare datasets ==========
    split_seed = 42
    train_fingerprint = getattr(data["train"], "_fingerprint", "unknown")
    cache_key, cache_spec = build_tokenized_cache_key(
        data_path=data_path,
        base_model=base_model,
        cutoff_len=cutoff_len,
        train_on_inputs=train_on_inputs,
        val_set_size=val_set_size,
        split_seed=split_seed,
        train_fingerprint=train_fingerprint,
    )
    cache_dir = os.path.join(tokenized_cache_root, cache_key)
    cache_meta_path = os.path.join(cache_dir, "cache_meta.json")
    loaded_from_cache = False

    if (not overwrite_tokenized_cache) and os.path.isdir(cache_dir):
        try:
            cached_ds = load_from_disk(cache_dir)
            if isinstance(cached_ds, DatasetDict) and "train" in cached_ds:
                if (val_set_size <= 0) or ("val" in cached_ds):
                    train_data = cached_ds["train"]
                    val_data = cached_ds["val"] if "val" in cached_ds else None
                    loaded_from_cache = True
                    print(f"Tokenized dataset cache hit: {cache_dir}")
                else:
                    print(f"Tokenized cache found but missing val split, rebuilding: {cache_dir}")
            else:
                print(f"Tokenized cache format mismatch, rebuilding: {cache_dir}")
        except Exception as e:
            print(f"Tokenized cache load failed ({e}), rebuilding: {cache_dir}")

    if not loaded_from_cache:
        print(f"Tokenized dataset cache miss: {cache_dir}")
        if val_set_size > 0:
            train_val = data["train"].train_test_split(
                test_size=val_set_size, shuffle=True, seed=split_seed
            )
            train_data = train_val["train"].map(generate_and_tokenize_prompt)
            val_data = train_val["test"].map(generate_and_tokenize_prompt)
            to_save = DatasetDict({"train": train_data, "val": val_data})
        else:
            train_data = data["train"].map(generate_and_tokenize_prompt)
            val_data = None
            to_save = DatasetDict({"train": train_data})

        os.makedirs(tokenized_cache_root, exist_ok=True)
        to_save.save_to_disk(cache_dir)
        with open(cache_meta_path, "w", encoding="utf-8") as f:
            json.dump(cache_spec, f, indent=2, ensure_ascii=False)
        print(f"Saved tokenized dataset cache: {cache_dir}")

    # Keep trainable adapter params in fp32 for optimizer-state stability.
    # Jittor AdamW stores moments in the same dtype as parameters; fp16 params
    # imply fp16 moments, which can destabilize quickly.
    converted_to_fp32 = 0
    for pname, p in model.named_parameters():
        if p.requires_grad and p.dtype != "float32":
            with jt.no_grad():
                p_fp32 = p.float32()
            p_fp32.start_grad()
            set_nested_attr(model, pname, p_fp32)
            converted_to_fp32 += 1
    if converted_to_fp32 > 0:
        print(f"Converted trainable params to fp32: {converted_to_fp32}")

    # Jittor may keep stop_grad=True on some vars even when requires_grad=True,
    # especially after dtype-cast reassignment. Force-enable grads consistently.
    reenabled_grads = enforce_trainable_start_grad(model)
    if reenabled_grads > 0:
        print(f"Re-enabled start_grad on trainable params: {reenabled_grads}")

    # ========== Setup optimizer (Jittor AdamW) ==========
    trainable_named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    stop_grad_trainables = [n for n, p in trainable_named_params if p.is_stop_grad()]
    if stop_grad_trainables:
        preview = ", ".join(stop_grad_trainables[:3])
        print(
            f"[warn] trainable params still stop_grad=True: {len(stop_grad_trainables)} "
            f"(e.g., {preview})"
        )
    magnitude_named_params = [(n, p) for n, p in trainable_named_params if "weight_m_wdecomp" in n]
    direction_named_params = [(n, p) for n, p in trainable_named_params if "weight_m_wdecomp" not in n]

    optimizer_param_groups = []
    if direction_named_params:
        optimizer_param_groups.append({
            "params": [p for _, p in direction_named_params],
            "lr_ratio": dora_direction_lr_ratio,
            "name": "dora_direction",
        })
    if magnitude_named_params:
        optimizer_param_groups.append({
            "params": [p for _, p in magnitude_named_params],
            "lr_ratio": dora_magnitude_lr_ratio,
            "name": "dora_magnitude",
        })
    magnitude_bounds = build_dora_magnitude_bounds(
        magnitude_named_params,
        min_value=dora_magnitude_min,
        min_ratio=dora_magnitude_min_ratio,
        max_ratio=dora_magnitude_max_ratio,
    )
    clamp_dora_magnitude_params(magnitude_bounds)
    magnitude_sentinels = build_magnitude_sentinels(magnitude_named_params, max_items=3)

    trainable_params = [p for _, p in trainable_named_params]
    print(f"Trainable parameter tensors: {len(trainable_params)}")
    print(f"  DoRA direction tensors: {len(direction_named_params)}")
    print(f"  DoRA magnitude tensors: {len(magnitude_named_params)}")
    print(f"  DoRA direction LR ratio: {dora_direction_lr_ratio:g}")
    print(f"  DoRA magnitude LR ratio: {dora_magnitude_lr_ratio:g}")
    print(f"  DoRA magnitude abs min: {dora_magnitude_min:g}")
    print(f"  DoRA magnitude min ratio: {dora_magnitude_min_ratio:g}")
    if dora_magnitude_max_ratio > 0.0:
        print(f"  DoRA magnitude max ratio: {dora_magnitude_max_ratio:g}")
    else:
        print("  DoRA magnitude max ratio: disabled")
    if debug_dora_stats and magnitude_sentinels:
        print("  DoRA magnitude sentinels:")
        for item in magnitude_sentinels:
            print(
                f"    {item['name']} | init_abs_mean={item['init_abs_mean']:.6f}"
            )
    if trainable_named_params:
        p0_name, p0 = trainable_named_params[0]
        print(
            f"First trainable param: {p0_name} | dtype={p0.dtype} | stop_grad={p0.is_stop_grad()}"
        )
    optimizer = jt.optim.AdamW(
        optimizer_param_groups,
        lr=learning_rate,
        eps=1e-8,
        betas=(0.9, 0.999),
        weight_decay=weight_decay,
    )

    adam_step = 0
    # ========== Dynamic loss scaling (GradScaler equivalent) ==========
    # PyTorch AMP uses GradScaler to scale loss before backward, preventing
    # fp16 gradient underflow during backprop through many layers.
    # Without this, small gradients underflow to 0 → noisy updates → instability.
    loss_scale = float(max(1.0, init_loss_scale))
    max_loss_scale = float(max(1.0, max_loss_scale))
    min_loss_scale = float(max(1.0, min_loss_scale))
    loss_scale_growth_interval = int(max(1, loss_scale_growth_interval))
    consecutive_good_steps = 0
    skipped_steps = 0

    # ========== Compute training schedule ==========
    num_train_samples = len(train_data)
    micro_steps_per_epoch = num_train_samples // micro_batch_size
    optimizer_steps_per_epoch = micro_steps_per_epoch // gradient_accumulation_steps
    total_optimizer_steps_raw = optimizer_steps_per_epoch * num_epochs
    total_optimizer_steps = (
        min(total_optimizer_steps_raw, max_steps)
        if max_steps > 0 else total_optimizer_steps_raw
    )

    print(f"\n{'='*50}")
    print(f"  Training samples:            {num_train_samples}")
    print(f"  Micro batch size:            {micro_batch_size}")
    print(f"  Gradient accumulation steps: {gradient_accumulation_steps}")
    print(f"  Effective batch size:        {micro_batch_size * gradient_accumulation_steps}")
    print(f"  Optimizer steps per epoch:   {optimizer_steps_per_epoch}")
    print(f"  Total optimizer steps:       {total_optimizer_steps}")
    if max_steps > 0:
        print(f"  Max steps override:          {max_steps}")
    print(f"  Warmup steps:                {warmup_steps}")
    print(f"  Logging steps:               {logging_steps}")
    if save_step > 0:
        print(f"  Save step:                   {save_step}")
    else:
        print("  Save step:                   disabled")
    print(f"  Loss backward mode:          {loss_backward_mode}")
    print(f"  Surrogate grad scale:        {sgs:g}")
    print(f"  Init/max/min loss scale:     {loss_scale:.0f}/{max_loss_scale:.0f}/{min_loss_scale:.0f}")
    print(f"  Loss scale growth interval:  {loss_scale_growth_interval}")
    print(f"  Autograd fallback enabled:   {autograd_fallback_to_surrogate}")
    print(f"  Autograd fallback patience:  {autograd_fallback_patience}")
    print(f"  Fallback surrogate scale:    {autograd_fallback_surrogate_grad_scale:g}")
    print(f"  Fallback min grad norm:      {autograd_fallback_min_grad_norm:g}")
    print(f"  Fallback loss threshold:     {autograd_fallback_loss_threshold:g}")
    print(f"  Exact RMSNorm grad:          {use_exact_rms}")
    print(f"  Exact SwiGLU grad:           {use_exact_swiglu}")
    print(f"  LR at step 1:                {get_lr(1, warmup_steps, total_optimizer_steps, learning_rate):.2e}")
    print(f"{'='*50}\n")

    os.makedirs(output_dir, exist_ok=True)
    metrics_log_path = None
    metrics_fp = None
    if metrics_log_file and metrics_log_file.lower() not in ("none", "null", "off", "false", "0"):
        if os.path.isabs(metrics_log_file):
            metrics_log_path = metrics_log_file
        else:
            metrics_log_path = os.path.join(output_dir, metrics_log_file)
        metrics_dir = os.path.dirname(metrics_log_path)
        if metrics_dir:
            os.makedirs(metrics_dir, exist_ok=True)
        metrics_fp = open(metrics_log_path, "w", encoding="utf-8")
        metrics_fp.write(
            "step,epoch,split,loss,lr,elapsed_s,loss_scale,grad_norm,best_eval_loss\n"
        )
        metrics_fp.flush()
        print(f"Metrics log path: {metrics_log_path}")

    # ========== Training loop ==========
    global_step = 0
    best_eval_loss = float('inf')
    lr = 0.0
    start_time = time.time()
    autograd_zero_grad_warned = False
    autograd_zero_grad_streak = 0
    runtime_surrogate_grad_scale = sgs

    for epoch in range(num_epochs):
        if global_step >= total_optimizer_steps:
            break
        print(f"\n===== Epoch {epoch + 1}/{num_epochs} =====")
        model.train()

        # Shuffle training indices
        indices = list(range(num_train_samples))
        random.shuffle(indices)

        epoch_loss = 0.0
        epoch_loss_logged_steps = 0
        micro_idx = 0  # tracks position in shuffled indices

        for opt_step in range(optimizer_steps_per_epoch):
            if global_step >= total_optimizer_steps:
                break
            current_step = global_step + 1
            # IMPORTANT: compute LR BEFORE optimizer update.
            # If done after update, step 1 incorrectly uses base LR (no warmup).
            lr = get_lr(current_step, warmup_steps, total_optimizer_steps, learning_rate)
            step_loss_for_log = 0.0
            step_total_norm = 0.0

            if gradient_accumulation_steps == 1:
                # No accumulation: single forward + backward
                batch_start = micro_idx
                batch_end = min(micro_idx + micro_batch_size, num_train_samples)
                batch_idx = indices[batch_start:batch_end]
                micro_idx = batch_end

                batch = [train_data[j] for j in batch_idx]
                collated = collate_batch(batch, pad_token_id=tokenizer.pad_token_id)

                outputs = model(
                    input_ids=collated['input_ids'],
                    labels=collated['labels'],
                    attention_mask=collated['attention_mask'],
                    return_real_loss=(current_step % logging_steps == 0),
                )
                real_loss_var = outputs.real_loss_value
                surrogate_grad_scale = float(getattr(outputs, "surrogate_grad_scale", 1.0))
                step_valid_tokens = int(collated.get("valid_tokens", 1))

                # CE uses MEAN reduction in model forward (loss ~2).
                # Cast loss to fp32 BEFORE multiplying by loss_scale so that
                # large scales (e.g. 32768) don't overflow fp16 (max 65504).
                scaled_loss = outputs.loss.float32() * loss_scale
                optimizer.backward(scaled_loss)
                # Do not fetch loss scalar before sync/gc. Fetching (numpy/item)
                # forces graph execution while peak activation memory is still high.
                # That can trigger OOM at micro_batch_size=4.
                loss_for_log_var = real_loss_var
                del outputs, collated, scaled_loss, real_loss_var
                # Force execution to release forward graph early; otherwise
                # lazy graph growth can trigger OOM in long training runs.
                jt.sync_all()
                jt.gc()
                if current_step % logging_steps == 0:
                    step_loss_for_log = scalar_var(loss_for_log_var)
                del loss_for_log_var

                grads = get_optimizer_grads(optimizer)
                raw_total_norm = None
                grad_normalizer = (
                    loss_scale
                    * max(surrogate_grad_scale, 1e-12)
                )
                unscale_grads(grads, grad_normalizer)
                total_norm, clip_coef, has_inf_nan = clip_grads(grads, max_grad_norm)
                step_total_norm = total_norm
                avg_loss_for_stall = (
                    step_loss_for_log / max(1, gradient_accumulation_steps)
                    if (current_step % logging_steps == 0) else -1.0
                )
                zero_grad_underflow = (
                    (loss_backward_mode == "autograd")
                    and (not has_inf_nan)
                    and (total_norm == 0.0)
                )
                low_grad_high_loss_stall = (
                    (loss_backward_mode == "autograd")
                    and (not has_inf_nan)
                    and (total_norm <= autograd_fallback_min_grad_norm)
                    and (avg_loss_for_stall >= autograd_fallback_loss_threshold)
                )
                if zero_grad_underflow or low_grad_high_loss_stall:
                    autograd_zero_grad_streak += 1
                    stall_reason = "zero_grad" if zero_grad_underflow else "low_grad_high_loss"
                    if raw_total_norm is None:
                        raw_total_norm = grad_norm_value(grads)
                    grad_tensor_count = len(grads)
                    old_scale = loss_scale
                    if loss_scale < max_loss_scale:
                        loss_scale = min(max_loss_scale, loss_scale * 2.0)
                    consecutive_good_steps = 0
                    skipped_steps += 1
                    print(
                        f"    [autograd] grad_stall({stall_reason})! scale->{loss_scale:.0f} "
                        f"(old {old_scale:.0f}, skipped {skipped_steps}, tensors {grad_tensor_count}, "
                        f"raw_norm {raw_total_norm:.4e}, post_norm {total_norm:.4e}, "
                        f"loss {avg_loss_for_stall:.4f})"
                    )
                    if (loss_scale >= max_loss_scale) and (not autograd_zero_grad_warned):
                        print(
                            "    [autograd] zero gradients persist at max loss scale; "
                            "gradient flow is likely broken."
                        )
                        autograd_zero_grad_warned = True
                    if (
                        autograd_fallback_to_surrogate
                        and loss_backward_mode == "autograd"
                        and autograd_zero_grad_streak >= autograd_fallback_patience
                    ):
                        loss_backward_mode = "surrogate"
                        runtime_surrogate_grad_scale = autograd_fallback_surrogate_grad_scale
                        set_runtime_loss_knobs(
                            model,
                            loss_backward_mode=loss_backward_mode,
                            surrogate_grad_scale=runtime_surrogate_grad_scale,
                        )
                        autograd_zero_grad_streak = 0
                        print(
                            f"    [autograd] fallback->surrogate at step {current_step} "
                            f"(surrogate_grad_scale={runtime_surrogate_grad_scale:g})"
                        )
                    optimizer.zero_grad()
                elif has_inf_nan:
                    loss_scale = max(min_loss_scale, loss_scale / 2.0)
                    consecutive_good_steps = 0
                    autograd_zero_grad_streak = 0
                    skipped_steps += 1
                    print(f"    [scaler] inf/nan! scale->{loss_scale:.0f} (skipped {skipped_steps})")
                    optimizer.zero_grad()
                else:
                    autograd_zero_grad_streak = 0
                    if current_step % logging_steps == 0:
                        print(
                            f"    [diag] grad_norm={total_norm:.4f} "
                            f"clip={clip_coef:.4f} scale={loss_scale:.0f}"
                        )
                        if debug_dora_stats and magnitude_sentinels:
                            sentinel_stats = collect_magnitude_sentinel_stats(magnitude_sentinels)
                            for st in sentinel_stats:
                                print(
                                    f"      [dora_m] {st['name']} | ratio={st['ratio']:.4f} "
                                    f"abs_mean={st['abs_mean']:.6f} min={st['min']:.6f} max={st['max']:.6f}"
                                )
                    adam_step += 1
                    optimizer.n_step = adam_step
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr * float(pg.get("lr_ratio", 1.0))
                    optimizer.step()
                    clamp_dora_magnitude_params(magnitude_bounds)

                    consecutive_good_steps += 1
                    if consecutive_good_steps >= loss_scale_growth_interval:
                        loss_scale = min(max_loss_scale, loss_scale * 2.0)
                        consecutive_good_steps = 0
                        print(f"    [scaler] scale_up->{loss_scale:.0f}")
            else:
                surrogate_grad_scale = 1.0
                step_valid_tokens = 0

                for accum in range(gradient_accumulation_steps):
                    batch_start = micro_idx
                    batch_end = min(micro_idx + micro_batch_size, num_train_samples)
                    batch_idx = indices[batch_start:batch_end]
                    micro_idx = batch_end

                    batch = [train_data[j] for j in batch_idx]
                    collated = collate_batch(batch, pad_token_id=tokenizer.pad_token_id)

                    outputs = model(
                        input_ids=collated['input_ids'],
                        labels=collated['labels'],
                        attention_mask=collated['attention_mask'],
                        return_real_loss=(current_step % logging_steps == 0),
                    )
                    micro_loss = outputs.loss
                    real_loss_var = outputs.real_loss_value
                    surrogate_grad_scale = float(getattr(outputs, "surrogate_grad_scale", 1.0))
                    step_valid_tokens += int(collated.get("valid_tokens", 1))

                    scaled_micro_loss = micro_loss.float32() * loss_scale
                    optimizer.backward(scaled_micro_loss)
                    loss_for_log_var = real_loss_var
                    del outputs, collated, micro_loss, real_loss_var, scaled_micro_loss
                    jt.sync_all()
                    jt.gc()
                    if current_step % logging_steps == 0:
                        step_loss_for_log += scalar_var(loss_for_log_var)
                    del loss_for_log_var
                grads = get_optimizer_grads(optimizer)
                raw_total_norm = None
                grad_normalizer = (
                    loss_scale
                    * max(surrogate_grad_scale, 1e-12)
                    * gradient_accumulation_steps
                )
                unscale_grads(grads, grad_normalizer)
                total_norm, clip_coef, has_inf_nan = clip_grads(grads, max_grad_norm)
                step_total_norm = total_norm
                avg_loss_for_stall = (
                    step_loss_for_log / max(1, gradient_accumulation_steps)
                    if (current_step % logging_steps == 0) else -1.0
                )
                zero_grad_underflow = (
                    (loss_backward_mode == "autograd")
                    and (not has_inf_nan)
                    and (total_norm == 0.0)
                )
                low_grad_high_loss_stall = (
                    (loss_backward_mode == "autograd")
                    and (not has_inf_nan)
                    and (total_norm <= autograd_fallback_min_grad_norm)
                    and (avg_loss_for_stall >= autograd_fallback_loss_threshold)
                )
                if zero_grad_underflow or low_grad_high_loss_stall:
                    autograd_zero_grad_streak += 1
                    stall_reason = "zero_grad" if zero_grad_underflow else "low_grad_high_loss"
                    if raw_total_norm is None:
                        raw_total_norm = grad_norm_value(grads)
                    grad_tensor_count = len(grads)
                    old_scale = loss_scale
                    if loss_scale < max_loss_scale:
                        loss_scale = min(max_loss_scale, loss_scale * 2.0)
                    consecutive_good_steps = 0
                    skipped_steps += 1
                    print(
                        f"    [autograd] grad_stall({stall_reason})! scale->{loss_scale:.0f} "
                        f"(old {old_scale:.0f}, skipped {skipped_steps}, tensors {grad_tensor_count}, "
                        f"raw_norm {raw_total_norm:.4e}, post_norm {total_norm:.4e}, "
                        f"loss {avg_loss_for_stall:.4f})"
                    )
                    if (loss_scale >= max_loss_scale) and (not autograd_zero_grad_warned):
                        print(
                            "    [autograd] zero gradients persist at max loss scale; "
                            "gradient flow is likely broken."
                        )
                        autograd_zero_grad_warned = True
                    if (
                        autograd_fallback_to_surrogate
                        and loss_backward_mode == "autograd"
                        and autograd_zero_grad_streak >= autograd_fallback_patience
                    ):
                        loss_backward_mode = "surrogate"
                        runtime_surrogate_grad_scale = autograd_fallback_surrogate_grad_scale
                        set_runtime_loss_knobs(
                            model,
                            loss_backward_mode=loss_backward_mode,
                            surrogate_grad_scale=runtime_surrogate_grad_scale,
                        )
                        autograd_zero_grad_streak = 0
                        print(
                            f"    [autograd] fallback->surrogate at step {current_step} "
                            f"(surrogate_grad_scale={runtime_surrogate_grad_scale:g})"
                        )
                    optimizer.zero_grad()
                elif has_inf_nan:
                    loss_scale = max(min_loss_scale, loss_scale / 2.0)
                    consecutive_good_steps = 0
                    autograd_zero_grad_streak = 0
                    skipped_steps += 1
                    print(f"    [scaler] inf/nan! scale->{loss_scale:.0f} (skipped {skipped_steps})")
                    optimizer.zero_grad()
                else:
                    autograd_zero_grad_streak = 0
                    if current_step % logging_steps == 0:
                        print(
                            f"    [diag] grad_norm={total_norm:.4f} "
                            f"clip={clip_coef:.4f} scale={loss_scale:.0f}"
                        )
                        if debug_dora_stats and magnitude_sentinels:
                            sentinel_stats = collect_magnitude_sentinel_stats(magnitude_sentinels)
                            for st in sentinel_stats:
                                print(
                                    f"      [dora_m] {st['name']} | ratio={st['ratio']:.4f} "
                                    f"abs_mean={st['abs_mean']:.6f} min={st['min']:.6f} max={st['max']:.6f}"
                                )

                    adam_step += 1
                    optimizer.n_step = adam_step
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr * float(pg.get("lr_ratio", 1.0))
                    optimizer.step()
                    clamp_dora_magnitude_params(magnitude_bounds)

                    consecutive_good_steps += 1
                    if consecutive_good_steps >= loss_scale_growth_interval:
                        loss_scale = min(max_loss_scale, loss_scale * 2.0)
                        consecutive_good_steps = 0
                        print(f"    [scaler] scale_up->{loss_scale:.0f}")
            global_step = current_step

            if global_step % logging_steps == 0:
                avg_micro_loss = step_loss_for_log / gradient_accumulation_steps
                epoch_loss += avg_micro_loss
                epoch_loss_logged_steps += 1
            else:
                avg_micro_loss = float("nan")

            # Logging
            if global_step % logging_steps == 0:
                elapsed = time.time() - start_time
                avg_step_time = elapsed / global_step
                eta_s = avg_step_time * (total_optimizer_steps - global_step)
                eta_h = eta_s / 3600
                print(
                    f"  Step {global_step}/{total_optimizer_steps} | "
                    f"Loss: {avg_micro_loss:.4f} | "
                    f"LR: {lr:.2e} | "
                    f"Time: {elapsed:.0f}s | "
                    f"ETA: {eta_h:.1f}h"
                )
                if metrics_fp is not None:
                    best_eval_str = f"{best_eval_loss:.6f}" if np.isfinite(best_eval_loss) else ""
                    metrics_fp.write(
                        f"{global_step},{epoch + 1},train,{avg_micro_loss:.6f},{lr:.8e},{elapsed:.3f},"
                        f"{loss_scale:.0f},{step_total_norm:.6f},{best_eval_str}\n"
                    )
                    metrics_fp.flush()

            # Save checkpoint
            if save_step > 0 and (global_step % save_step == 0):
                save_path = os.path.join(output_dir, f"checkpoint-{global_step}")
                os.makedirs(save_path, exist_ok=True)
                print(f"  Saving checkpoint to {save_path}...")
                model.save_pretrained(save_path)

            # Evaluation
            if val_data is not None and global_step % eval_step == 0:
                print(f"  Evaluating at step {global_step}...")
                eval_loss = evaluate_model(model, val_data, micro_batch_size,
                                           pad_token_id=tokenizer.pad_token_id)
                print(f"  Eval Loss: {eval_loss:.4f} | Best: {best_eval_loss:.4f}")
                if metrics_fp is not None:
                    elapsed = time.time() - start_time
                    best_eval_str = f"{best_eval_loss:.6f}" if np.isfinite(best_eval_loss) else ""
                    metrics_fp.write(
                        f"{global_step},{epoch + 1},eval,{eval_loss:.6f},{lr:.8e},{elapsed:.3f},"
                        f"{loss_scale:.0f},,{best_eval_str}\n"
                    )
                    metrics_fp.flush()
                if eval_loss < best_eval_loss:
                    best_eval_loss = eval_loss
                    print(f"  New best! Saving to {output_dir}...")
                    model.save_pretrained(output_dir)
                model.train()

            # Periodic memory cleanup
            if global_step % 50 == 0:
                jt.gc()

        avg_epoch_loss = epoch_loss / max(1, epoch_loss_logged_steps)
        elapsed = time.time() - start_time
        print(f"Epoch {epoch + 1} done | Avg Loss: {avg_epoch_loss:.4f} | Total Time: {elapsed:.0f}s")

    # ========== Final save ==========
    # Only overwrite if we never saved a best model during eval
    if best_eval_loss == float('inf'):
        print(f"\nNo eval-based best model saved. Saving final model to {output_dir}...")
        model.save_pretrained(output_dir)
    else:
        print(f"\nBest eval model already saved to {output_dir} (eval_loss={best_eval_loss:.4f}). Skipping final overwrite.")

    total_time = time.time() - start_time
    print(f"\nTraining complete! Total time: {total_time:.0f}s")
    if metrics_fp is not None:
        metrics_fp.close()
        print(f"Saved metrics CSV: {metrics_log_path}")
    print("\n If there's a warning about missing keys above, please disregard :)")


def generate_prompt(data_point):
    # sorry about the formatting disaster gotta move fast
    if data_point["input"]:
        return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

                ### Instruction:
                {data_point["instruction"]}

                ### Input:
                {data_point["input"]}

                ### Response:
                {data_point["output"]}"""  # noqa: E501
    else:
        return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

                ### Instruction:
                {data_point["instruction"]}

                ### Response:
                {data_point["output"]}"""  # noqa: E501


if __name__ == "__main__":
    fire.Fire(train)


