# Copyright (c) 2024 - Jittor LLaMA Implementation for DoRA
# Adapted from HuggingFace Transformers LlamaModel
# This implementation is compatible with llama-7b-hf weights

import math
import os
from dataclasses import dataclass
from typing import Optional, Tuple, List

import jittor as jt
from jittor import nn, Module


class LinearNoInit(Module):
    """
    Linear layer without weight initialization.
    Weights will be set later when loading from pretrained.
    This saves memory by not allocating float32 weights during model creation.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Create small placeholder weights (will be replaced when loading)
        # Using float16 and tiny size to minimize memory
        self.weight = jt.zeros((out_features, in_features), dtype="float16")
        if bias:
            self.bias = jt.zeros(out_features, dtype="float16")
        else:
            self.bias = None

    def execute(self, x):
        return jt.nn.linear(x, self.weight, self.bias)


class EmbeddingNoInit(Module):
    """
    Embedding layer without weight initialization.
    Weights will be set later when loading from pretrained.
    """
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        # Create placeholder weights in float16
        self.weight = jt.zeros((num_embeddings, embedding_dim), dtype="float16")

    def execute(self, x):
        return self.weight[x]


@dataclass
class LlamaConfig:
    """LLaMA model configuration"""
    vocab_size: int = 32000
    hidden_size: int = 4096
    intermediate_size: int = 11008
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: Optional[int] = None  # For GQA, None means MHA
    max_position_embeddings: int = 2048
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    tie_word_embeddings: bool = False  # LLaMA-7B uses separate lm_head weight
    model_type: str = "llama"  # Required by get_peft_model

    def __post_init__(self):
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads

    def to_dict(self):
        """Convert config to dict, compatible with HuggingFace API."""
        from dataclasses import asdict
        return asdict(self)


class LlamaRMSNorm(Module):
    """RMS Normalization"""
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        # Initialize as float16 to save memory (will be replaced when loading weights)
        self.weight = jt.ones(hidden_size, dtype="float16")
        self.variance_epsilon = eps
        # Debug switch: keep true RMSNorm gradient path (fp16) instead of
        # straight-through no_grad approximation.
        self.exact_rmsnorm_grad = False

    def execute(self, hidden_states):
        input_dtype = hidden_states.dtype
        # Full RMSNorm in fp32 with complete gradient graph.
        # Pattern: fp16 input → .float32().stop_fuse() → fp32 compute →
        #          .cast(fp16).stop_fuse() → fp16 output
        # Backward automatically reverses: fp16 grad → fp32 backward → fp16 grad.
        # stop_fuse() on OUTPUT only: prevents fp32 result from fusing with
        # downstream fp16 matmul. Input-side .float32() is a safe upcast that
        # doesn't need a barrier, saving ~128 kernel launches per forward pass.
        h_fp32 = hidden_states.float32()
        variance = (h_fp32 * h_fp32).mean(-1, keepdims=True)
        inv_rms = jt.rsqrt(variance + self.variance_epsilon)
        normed = h_fp32 * inv_rms
        return (self.weight.float32() * normed).cast(input_dtype).stop_fuse()


class LlamaRotaryEmbedding(Module):
    """Rotary Position Embedding (RoPE)"""
    def __init__(self, dim: int, max_position_embeddings: int = 2048, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        inv_freq = 1.0 / (self.base ** (jt.arange(0, self.dim, 2).float32() / self.dim))
        self.inv_freq = inv_freq
        self.inv_freq.stop_grad()  # RoPE frequencies are constants, never trained

        self._set_cos_sin_cache(max_position_embeddings)

    def _set_cos_sin_cache(self, seq_len: int):
        self.max_seq_len_cached = seq_len
        # CRITICAL: compute under no_grad so cos/sin are leaf Vars with NO
        # backward connection to inv_freq (float32).  Without this, the
        # .cast("float16") backward injects fp32 nodes into the computation
        # graph; Jittor's operator fusion then mixes them with fp16 attention
        # matmul backward, causing cublas_batched_matmul dtype mismatch.
        with jt.no_grad():
            t = jt.arange(seq_len).float32()
            freqs = jt.outer(t, self.inv_freq)
            emb = jt.concat((freqs, freqs), dim=-1)
            self.cos_cached = emb.cos().cast("float16")
            self.sin_cached = emb.sin().cast("float16")
        self.cos_cached.stop_grad()
        self.sin_cached.stop_grad()

    def execute(self, x, seq_len: int):
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len)
        return (
            self.cos_cached[:seq_len],
            self.sin_cached[:seq_len],
        )


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return jt.concat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids):
    """Apply rotary position embedding to query and key tensors."""
    cos = cos[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
    sin = sin[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
    # cos/sin are already float16 from cache, no cast needed
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class LlamaAttention(Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )

        self.q_proj = LinearNoInit(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = LinearNoInit(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = LinearNoInit(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = LinearNoInit(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        self.rotary_emb = LlamaRotaryEmbedding(
            self.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )

    def execute(
        self,
        hidden_states: jt.Var,
        attention_mask: Optional[jt.Var] = None,
        position_ids: Optional[jt.Var] = None,
        past_key_value: Optional[Tuple[jt.Var]] = None,
        use_cache: bool = False,
    ) -> Tuple[jt.Var, Optional[jt.Var], Optional[Tuple[jt.Var]]]:
        bsz, q_len, _ = hidden_states.shape

        # No redundant .cast() — linear layers already return matching dtype
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        if q_len == 1:
            # KV cache step: view directly to [bsz, heads, 1, head_dim] — skip transpose
            # For size-1 seq dim, view and view+transpose produce identical memory layout
            query_states = query_states.view(bsz, self.num_heads, 1, self.head_dim)
            key_states = key_states.view(bsz, self.num_key_value_heads, 1, self.head_dim)
            value_states = value_states.view(bsz, self.num_key_value_heads, 1, self.head_dim)
        else:
            query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
            value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value[0].shape[-2]

        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            key_states = jt.concat([past_key_value[0], key_states], dim=2)
            value_states = jt.concat([past_key_value[1], value_states], dim=2)

        past_key_value = (key_states, value_states) if use_cache else None

        # Repeat KV for GQA
        if self.num_key_value_groups > 1:
            key_states = key_states.repeat(1, self.num_key_value_groups, 1, 1)
            value_states = value_states.repeat(1, self.num_key_value_groups, 1, 1)

        # Keep entire attention computation in fp16 to prevent Jittor's
        # operator fusion from mixing fp32 backward gradients with fp16 matmul.
        # Use fp16 scale constant to avoid Python float → fp32 promotion.
        # stop_grad() prevents the fp32→fp16 cast backward from leaking fp32
        # nodes into Jittor's fused attention backward kernel.
        scale_val = 1.0 / math.sqrt(self.head_dim)
        scale_fp16 = jt.array([scale_val]).cast(query_states.dtype).stop_grad()

        if attention_mask is not None:
            attn_weights = jt.matmul(query_states, key_states.transpose(2, 3))
            attn_weights = attn_weights * scale_fp16
            attn_weights = attn_weights + attention_mask
            # Softmax in fp32 with full gradient, then cast back to fp16.
            # Prevents gradient precision loss for low-probability tokens.
            attn_weights = jt.nn.softmax(
                attn_weights.float32(), dim=-1
            ).cast(query_states.dtype).stop_fuse()
        else:
            attn_weights = jt.matmul(query_states, key_states.transpose(2, 3))
            attn_weights = attn_weights * scale_fp16
            attn_weights = jt.nn.softmax(
                attn_weights.float32(), dim=-1
            ).cast(query_states.dtype).stop_fuse()

        attn_output = jt.matmul(attn_weights, value_states)

        if q_len == 1:
            # For seq_len=1, matmul output is [bsz, heads, 1, head_dim] (contiguous)
            # View directly — no transpose needed
            attn_output = attn_output.view(bsz, 1, self.hidden_size)
        else:
            attn_output = attn_output.transpose(1, 2).view(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)

        return attn_output, None, past_key_value


class LlamaMLP(Module):
    """LLaMA MLP with SiLU activation"""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        # Debug switch: keep true SiLU/sigmoid gradient path instead of
        # straight-through no_grad approximation.
        self.exact_swiglu_grad = False

        self.gate_proj = LinearNoInit(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = LinearNoInit(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = LinearNoInit(self.intermediate_size, self.hidden_size, bias=False)

    def execute(self, x):
        # SwiGLU: SiLU(gate) * up = gate * sigmoid(gate) * up
        # Sigmoid in fp32 with full gradient for backward precision.
        gate = self.gate_proj(x)
        sig = jt.sigmoid(gate.float32()).cast(gate.dtype).stop_fuse()
        gate = gate * sig
        up = self.up_proj(x)
        return self.down_proj(gate * up)


class LlamaDecoderLayer(Module):
    """LLaMA Transformer Decoder Layer"""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = LlamaAttention(config)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def execute(
        self,
        hidden_states: jt.Var,
        attention_mask: Optional[jt.Var] = None,
        position_ids: Optional[jt.Var] = None,
        past_key_value: Optional[Tuple[jt.Var]] = None,
        use_cache: bool = False,
        layer_idx: int = -1,
    ) -> Tuple[jt.Var, Optional[Tuple[jt.Var]]]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        hidden_states, _, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )

        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, present_key_value


class LlamaModel(Module):
    """LLaMA Model (transformer only, no LM head)"""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = EmbeddingNoInit(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([LlamaDecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def _prepare_attention_mask(self, attention_mask, input_shape, past_key_values_length):
        """Create causal mask for attention"""
        batch_size, seq_length = input_shape

        # Fast path: single-token generation with KV cache needs no mask.
        # The single new token can attend to all cached positions, so mask is all zeros.
        if seq_length == 1 and past_key_values_length > 0 and attention_mask is None:
            return None

        # Build mask under no_grad: the mask is a pure constant with no
        # trainable parameters.  Without no_grad, jt.full/zeros/array each
        # create fp32 Vars whose .cast("float16") backward injects fp32
        # nodes into Jittor's fused backward kernels.
        with jt.no_grad():
            LARGE_NEG = -65000.0
            mask = jt.full((seq_length, seq_length), LARGE_NEG).cast("float16")
            mask = jt.triu(mask, diagonal=1)

            if past_key_values_length > 0:
                mask = jt.concat([jt.zeros((seq_length, past_key_values_length)).cast("float16"), mask], dim=-1)

            mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, total_len]
            mask = mask.expand(batch_size, 1, -1, -1)

            if attention_mask is not None:
                # Combine with padding mask
                expanded_mask = attention_mask[:, None, None, :].cast("float16")
                large_neg = jt.array([LARGE_NEG]).cast("float16")
                one = jt.array([1.0]).cast("float16")
                expanded_mask = (one - expanded_mask) * large_neg
                mask = mask + expanded_mask

        mask.stop_grad()
        return mask

    def execute(
        self,
        input_ids: jt.Var,
        attention_mask: Optional[jt.Var] = None,
        position_ids: Optional[jt.Var] = None,
        past_key_values: Optional[List[Tuple[jt.Var]]] = None,
        use_cache: bool = False,
    ):
        batch_size, seq_length = input_ids.shape

        past_key_values_length = 0
        if past_key_values is not None:
            past_key_values_length = past_key_values[0][0].shape[2]

        if position_ids is None:
            position_ids = jt.arange(
                past_key_values_length, seq_length + past_key_values_length
            ).unsqueeze(0).expand(batch_size, -1)

        hidden_states = self.embed_tokens(input_ids)

        # Prepare attention mask
        attention_mask = self._prepare_attention_mask(
            attention_mask, (batch_size, seq_length), past_key_values_length
        )

        # Decoder layers
        next_cache = [] if use_cache else None
        for idx, decoder_layer in enumerate(self.layers):
            past_key_value = past_key_values[idx] if past_key_values is not None else None

            hidden_states, present_key_value = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                use_cache=use_cache,
                layer_idx=idx,
            )

            # stop_fuse() at layer boundary: prevents Jittor's operator fusion
            # from creating huge cross-layer fused ops. This limits peak memory
            # per fused op and allows the executor to free each layer's forward
            # intermediates (Q, K, V, attention weights, MLP intermediates)
            # before the next layer starts. Without this, Jittor may try to
            # fuse operations from multiple layers, keeping all their
            # intermediates alive simultaneously and causing OOM.
            hidden_states.stop_fuse()

            if use_cache:
                next_cache.append(present_key_value)

        hidden_states = self.norm(hidden_states)

        return hidden_states, next_cache


class LlamaForCausalLM(Module):
    """LLaMA Model with Language Model head"""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config
        self.model = LlamaModel(config)
        self.lm_head = LinearNoInit(config.hidden_size, config.vocab_size, bias=False)

        # Tie weights
        self.lm_head.weight = self.model.embed_tokens.weight

    def execute(
        self,
        input_ids: jt.Var,
        attention_mask: Optional[jt.Var] = None,
        position_ids: Optional[jt.Var] = None,
        past_key_values: Optional[List[Tuple[jt.Var]]] = None,
        labels: Optional[jt.Var] = None,
        use_cache: bool = False,
        **kwargs,  # Accept extra args from PeftModelForCausalLM (inputs_embeds, output_attentions, etc.)
    ):
        hidden_states, next_cache = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

        # lm_head output should already match hidden_states dtype (both fp16).
        # Avoid .cast() here: if lm_head ever returned fp32, the cast backward
        # would create fp32 gradients that conflict with fp16 weights in cublas.
        logits = self.lm_head(hidden_states)

        loss = None
        real_loss_var = None
        surrogate_grad_scale = 1.0
        # Logging-only true CE value can be expensive in surrogate mode.
        # Compute it only when the caller explicitly needs it.
        return_real_loss = bool(kwargs.get("return_real_loss", True))
        if labels is not None:
            # Shift for next token prediction
            shift_logits = logits[..., :-1, :]
            shift_labels = labels[..., 1:]
            flat_logits = shift_logits.reshape(-1, self.config.vocab_size)
            flat_labels = shift_labels.reshape(-1)
            loss_backward_mode = str(getattr(self, "loss_backward_mode", "surrogate")).strip().lower()

            if loss_backward_mode == "autograd":
                # PyTorch-like autograd path with fp32 CE computation.
                # logits(fp16) → float32() → fp32 CE → loss(fp32 scalar).
                # Backward: fp32 CE grad casts to fp16 at the float32() boundary.
                logits_fp32 = flat_logits.float32()
                stable = logits_fp32 - logits_fp32.max([1], keepdims=True)
                logsum = stable.exp().sum(1).log()

                # Build one-hot target in a way consistent with surrogate path.
                # ignore_index=-100 rows are masked out by `valid`.
                safe_labels = flat_labels * (flat_labels >= 0).int32()
                target_bc = safe_labels.broadcast(logits_fp32, [1])
                one_hot = (target_bc.index(1) == target_bc).float32()

                target_logit = (stable * one_hot).sum(1)
                valid = (flat_labels != -100).float32()
                nll = (logsum - target_logit) * valid
                # MEAN reduction in fp32 — loss value ~2, allowing loss_scale
                # to grow to 32768 for excellent gradient precision.
                n_valid = jt.maximum(valid.sum(), 1.0)
                n_valid.stop_grad()
                loss = nll.sum() / n_valid
                # IMPORTANT: stop_grad() is in-place in Jittor.
                # Never call it directly on `loss`, otherwise the actual training
                # loss used by backward is detached and all grads become zero.
                if return_real_loss:
                    real_loss_var = (loss * 1.0).stop_grad()
                surrogate_grad_scale = 1.0
            else:
                # --- Surrogate-loss technique for fp16-clean backward ---
                # Problem: Jittor's CE (and even manual exp/log/sum) can promote
                # fp16→fp32, producing fp32 gradients that crash cublas_batched_matmul.
                # Solution: compute the TRUE CE gradient entirely under jt.no_grad()
                # (in fp32, for accuracy — no backward nodes created), then build a
                # pure surrogate loss whose backward is guaranteed 100% fp16.
                #
                # Math:  d(CE)/d(logits) = (softmax(logits) - one_hot(target)) / N
                # Surrogate = sum(logits * stop_grad(ce_grad))
                #   → grad(surrogate, logits) = ce_grad  (exactly the CE gradient)
                #
                # IMPORTANT: Do NOT call flat_logits.stop_grad() — Jittor's
                # stop_grad() is IN-PLACE and would sever the gradient graph.
                # Using flat_logits directly inside jt.no_grad() is safe (verified
                # by diagnostic H1a: no_grad does not contaminate vars).
                with jt.no_grad():
                    # Use flat_logits directly — no stop_grad! (safe per H1a)
                    # Softmax in fp32 for numerical accuracy (safe: under no_grad)
                    probs = jt.nn.softmax(flat_logits.float32(), dim=-1)

                    # One-hot target (use label=0 for ignored positions)
                    safe_labels = flat_labels * (flat_labels >= 0).int32()
                    target_bc = safe_labels.broadcast(flat_logits, [1])
                    one_hot = (target_bc.index(1) == target_bc).float32()

                    # Valid token mask and count
                    valid = (flat_labels != -100).float32()
                    n_valid = jt.maximum(valid.sum(), 1.0)

                    # CE gradient = (softmax - one_hot) / n_valid, zeroed for
                    # ignored tokens.  Dividing by n_valid here matches MEAN
                    # reduction so loss_scale can grow to 32768.
                    ce_grad = (probs - one_hot) * valid.reshape(-1, 1) / n_valid

                    if return_real_loss:
                        # Actual CE loss value for logging (MEAN).
                        # CRITICAL: Do NOT call .numpy() or .item() here!
                        # Jittor uses lazy evaluation – the forward pass matmuls haven't
                        # executed yet.  Forcing sync here would make Jittor fuse fp32
                        # loss ops with fp16 matmul ops, crashing cublas.
                        # Instead, keep as a Var and extract in finetune.py AFTER
                        # jt.grad() + sync (when the graph has already been compiled).
                        stable = flat_logits.float32() - flat_logits.float32().max([1], keepdims=True)
                        logsum = stable.exp().sum(1).log()
                        target_logit = (stable * one_hot).sum(1)
                        nll = logsum - target_logit
                        real_loss_var = ((nll * valid).sum() / n_valid).stop_grad()

                # Cast & detach ce_grad OUTSIDE jt.no_grad().
                # ce_grad is a fresh Var from the no_grad block — stop_grad on
                # it is safe (it does NOT contaminate flat_logits).
                # Keep this moderate to avoid interacting too aggressively with
                # dynamic loss scaling in finetune.py.
                # Configurable external gradient gain. Keep default at 1.0 for
                # stability; finetune.py can override this on the model instance.
                surrogate_grad_scale = float(getattr(self, "surrogate_grad_scale", 1.0))
                if surrogate_grad_scale <= 0.0:
                    surrogate_grad_scale = 1.0
                # Quantization-aware projection:
                # After fp16 cast, CE gradient can lose exact row-wise zero-sum
                # property (sum_j dL/dlogit_j = 0), introducing a harmful bias that
                # shifts all logits together. Re-project each row back to zero-sum.
                with jt.no_grad():
                    ce_grad_q = (ce_grad * surrogate_grad_scale).cast("float16")
                    row_bias = ce_grad_q.float32().sum(1, keepdims=True) / float(self.config.vocab_size)
                    ce_grad_q = (ce_grad_q.float32() - row_bias).cast("float16")
                ce_grad_fp16 = ce_grad_q.stop_grad()

                # Pure surrogate loss: backward = ce_grad (fp16).
                # real_loss_var is a stopped Var — extract float AFTER jt.grad()+sync
                # in finetune.py to avoid premature fusion of fp32/fp16 ops.
                loss = (flat_logits * ce_grad_fp16).sum()

        return CausalLMOutput(
            loss=loss,
            logits=logits,
            past_key_values=next_cache,
            real_loss_value=real_loss_var if labels is not None else None,
            surrogate_grad_scale=surrogate_grad_scale,
        )

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, **kwargs):
        if past_key_values is not None:
            input_ids = input_ids[:, -1:]

        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            # Jittor: use .int64() instead of .long()
            position_ids = attention_mask.int64().cumsum(-1) - 1
            position_ids = jt.clamp(position_ids, min_v=0)
            if past_key_values is not None:
                position_ids = position_ids[:, -1].unsqueeze(-1)

        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": True,
            "position_ids": position_ids,
            "attention_mask": attention_mask,
        }

    @jt.no_grad()
    def generate(
        self,
        input_ids: jt.Var,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        do_sample: bool = False,
        num_beams: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
        memory_efficient: bool = False,
        **kwargs
    ):
        """Generation method supporting greedy, sampling, and beam search.

        Args:
            num_beams: Number of beams for beam search (1 = greedy/sampling)
            memory_efficient: If True, disables KV cache to save GPU memory (slower)
        """
        if num_beams > 1:
            return self._generate_beam_search(
                input_ids, max_new_tokens, num_beams, eos_token_id, pad_token_id
            )

        batch_size = input_ids.shape[0]
        attention_mask = jt.ones((batch_size, input_ids.shape[1]), dtype="float32")

        if memory_efficient:
            # No KV cache - recompute full sequence each step (slow but saves memory)
            for step in range(max_new_tokens):
                outputs = self.execute(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
                next_token_logits = outputs.logits[:, -1, :]

                if do_sample:
                    next_token_logits = next_token_logits / temperature
                    if top_k > 0:
                        indices_to_remove = next_token_logits < jt.topk(next_token_logits, top_k)[0][..., -1, None]
                        next_token_logits = jt.where(indices_to_remove, jt.full_like(next_token_logits, float('-inf')), next_token_logits)
                    probs = jt.nn.softmax(next_token_logits, dim=-1)
                    next_tokens = jt.multinomial(probs, num_samples=1).squeeze(1)
                else:
                    argmax_result = jt.argmax(next_token_logits, dim=-1)
                    next_tokens = argmax_result[0] if isinstance(argmax_result, tuple) else argmax_result

                input_ids = jt.concat([input_ids, next_tokens.unsqueeze(-1)], dim=-1)
                attention_mask = jt.concat([attention_mask, jt.ones((batch_size, 1), dtype="float32")], dim=-1)

                if (next_tokens == eos_token_id).all().numpy():
                    break
        else:
            # KV cache mode - only process new token after first pass (fast)
            # Optimization: don't grow input_ids/attention_mask each step
            past_key_values = None
            generated_tokens = []
            last_token_ids = None

            for step in range(max_new_tokens):
                if past_key_values is None:
                    # First step: process full input with causal mask
                    model_input_ids = input_ids
                    model_attn_mask = attention_mask
                else:
                    # Subsequent steps: single new token, no mask needed
                    model_input_ids = last_token_ids
                    model_attn_mask = None

                outputs = self.execute(
                    input_ids=model_input_ids,
                    attention_mask=model_attn_mask,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                next_token_logits = outputs.logits[:, -1, :]
                past_key_values = outputs.past_key_values

                if do_sample:
                    next_token_logits = next_token_logits / temperature
                    if top_k > 0:
                        indices_to_remove = next_token_logits < jt.topk(next_token_logits, top_k)[0][..., -1, None]
                        next_token_logits = jt.where(indices_to_remove, jt.full_like(next_token_logits, float('-inf')), next_token_logits)
                    probs = jt.nn.softmax(next_token_logits, dim=-1)
                    next_tokens = jt.multinomial(probs, num_samples=1).squeeze(1)
                else:
                    argmax_result = jt.argmax(next_token_logits, dim=-1)
                    next_tokens = argmax_result[0] if isinstance(argmax_result, tuple) else argmax_result

                last_token_ids = next_tokens.unsqueeze(-1)  # [batch, 1]
                generated_tokens.append(next_tokens)

                if (next_tokens == eos_token_id).all().numpy():
                    break

            # Build full sequence at the end (single concat instead of per-step)
            if generated_tokens:
                generated = jt.stack(generated_tokens, dim=-1)
                input_ids = jt.concat([input_ids, generated], dim=-1)

        return input_ids

    @jt.no_grad()
    def _generate_beam_search(self, input_ids, max_new_tokens, num_beams, eos_token_id, pad_token_id):
        """Beam search generation with KV cache for efficiency.

        Uses cached key/value states so each step only processes the new token
        instead of the entire sequence.
        """
        assert input_ids.shape[0] == 1, "Beam search supports batch_size=1"
        vocab_size = self.config.vocab_size
        input_len = input_ids.shape[1]

        # Step 1: Initial forward pass with KV cache
        attention_mask = jt.ones((1, input_len), dtype="float32")
        outputs = self.execute(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        next_logits = outputs.logits[:, -1, :]  # [1, vocab_size]
        past_key_values = outputs.past_key_values

        # Log probabilities in float32
        log_probs = jt.nn.log_softmax(next_logits.float32(), dim=-1)  # [1, vocab_size]

        # Select top num_beams tokens
        topk_log_probs, topk_indices = jt.topk(log_probs[0], num_beams)
        topk_log_probs = topk_log_probs.numpy()
        topk_indices = topk_indices.numpy()

        # Initialize beams
        beam_scores = topk_log_probs.tolist()
        beam_new_tokens = [[int(topk_indices[i])] for i in range(num_beams)]

        # Expand KV cache from batch=1 to batch=num_beams
        past_key_values = [
            (k.repeat(num_beams, 1, 1, 1), v.repeat(num_beams, 1, 1, 1))
            for k, v in past_key_values
        ]

        finished_beams = []
        best_finished_score = float('-inf')

        # Step 2: Extend beams token by token using KV cache
        for step in range(1, max_new_tokens):
            n_active = len(beam_scores)
            if n_active == 0:
                break

            # Early stopping: best finished beam already beats all active beams
            # (active scores can only decrease as log-probs are negative)
            if finished_beams and best_finished_score >= max(beam_scores):
                break

            # Only process the last generated token for each beam
            last_tokens = jt.array(
                [[beam_new_tokens[i][-1]] for i in range(n_active)], dtype="int32"
            )  # [n_active, 1]

            # Forward pass: single token + KV cache, no attention mask needed
            outputs = self.execute(
                input_ids=last_tokens,
                attention_mask=None,
                past_key_values=past_key_values,
                use_cache=True,
            )
            next_logits = outputs.logits[:, -1, :]  # [n_active, vocab_size]
            new_past_key_values = outputs.past_key_values

            # GPU-based candidate selection (avoids full .numpy() + np.argsort)
            log_probs = jt.nn.log_softmax(next_logits.float32(), dim=-1)  # [n_active, vocab_size]
            beam_scores_t = jt.array(beam_scores, dtype="float32").unsqueeze(1)  # [n_active, 1]
            total_scores = beam_scores_t + log_probs  # [n_active, vocab_size]
            flat_scores = total_scores.reshape(-1)  # [n_active * vocab_size]

            # Get top candidates on GPU
            k = min(2 * num_beams + num_beams, flat_scores.shape[0])  # extra margin for EOS
            topk_scores, topk_flat_ids = jt.topk(flat_scores, k)
            topk_scores_np = topk_scores.numpy()
            topk_flat_ids_np = topk_flat_ids.numpy()

            # Select top num_beams non-EOS candidates
            new_beam_scores = []
            new_beam_tokens = []
            beam_indices = []

            for i in range(k):
                if len(new_beam_scores) >= num_beams:
                    break
                score = float(topk_scores_np[i])
                bi = int(topk_flat_ids_np[i]) // vocab_size
                tid = int(topk_flat_ids_np[i]) % vocab_size

                if tid == eos_token_id:
                    finished_beams.append((score, beam_new_tokens[bi] + [tid]))
                    if score > best_finished_score:
                        best_finished_score = score
                else:
                    new_beam_scores.append(score)
                    new_beam_tokens.append(beam_new_tokens[bi] + [tid])
                    beam_indices.append(bi)

            if not new_beam_scores:
                break

            # Reorder KV cache: select cache entries matching the chosen beams
            # Skip reorder if beam order is unchanged (common case)
            if beam_indices == list(range(n_active)) and len(new_beam_scores) == n_active:
                past_key_values = new_past_key_values
            else:
                beam_idx = jt.array(beam_indices, dtype="int32")
                past_key_values = [
                    (k[beam_idx], v[beam_idx])
                    for k, v in new_past_key_values
                ]

            beam_scores = new_beam_scores
            beam_new_tokens = new_beam_tokens

        # Pick the best beam from finished + active
        all_final = finished_beams + [(s, t) for s, t in zip(beam_scores, beam_new_tokens)]
        all_final.sort(key=lambda x: x[0], reverse=True)

        best_score, best_new_tokens = all_final[0]
        best_seq = input_ids[0].numpy().tolist() + best_new_tokens

        return jt.array([best_seq], dtype="int32")


@dataclass
class CausalLMOutput:
    """Output class for causal language model"""
    loss: Optional[jt.Var] = None
    logits: jt.Var = None
    past_key_values: Optional[List[Tuple[jt.Var]]] = None
    hidden_states: Optional[Tuple[jt.Var]] = None
    attentions: Optional[Tuple[jt.Var]] = None
    real_loss_value: Optional[jt.Var] = None  # True CE loss Var (extract float AFTER sync)
    surrogate_grad_scale: float = 1.0


def load_llama_from_hf(model_path: str, config: Optional[LlamaConfig] = None, dtype: str = "float16") -> LlamaForCausalLM:
    """
    Load LLaMA model from HuggingFace format weights

    Args:
        model_path: Path to the HuggingFace model directory
        config: Optional LlamaConfig, if None will use default LLaMA-7B config
        dtype: Model dtype, default "float16" for memory efficiency

    Returns:
        LlamaForCausalLM model with loaded weights
    """
    import os
    import json
    import numpy as np

    # Load config from file if exists
    config_path = os.path.join(model_path, "config.json")
    if os.path.exists(config_path) and config is None:
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        config = LlamaConfig(
            vocab_size=config_dict.get('vocab_size', 32000),
            hidden_size=config_dict.get('hidden_size', 4096),
            intermediate_size=config_dict.get('intermediate_size', 11008),
            num_hidden_layers=config_dict.get('num_hidden_layers', 32),
            num_attention_heads=config_dict.get('num_attention_heads', 32),
            num_key_value_heads=config_dict.get('num_key_value_heads', None),
            max_position_embeddings=config_dict.get('max_position_embeddings', 2048),
            rms_norm_eps=config_dict.get('rms_norm_eps', 1e-6),
            rope_theta=config_dict.get('rope_theta', 10000.0),
            tie_word_embeddings=config_dict.get('tie_word_embeddings', False),
        )
    elif config is None:
        config = LlamaConfig()  # Default LLaMA-7B config

    # IMPORTANT: Temporarily disable CUDA to create model on CPU
    # This avoids GPU memory issues during initialization
    original_use_cuda = jt.flags.use_cuda
    jt.flags.use_cuda = 0

    model = LlamaForCausalLM(config)

    # Load weights
    weight_files = sorted([f for f in os.listdir(model_path) if f.endswith('.bin')])
    if not weight_files:
        weight_files = [f for f in os.listdir(model_path) if f.endswith('.safetensors')]
        if weight_files:
            print("Found safetensors format. Please convert to .bin format first.")
            raise FileNotFoundError("No .bin weight files found")
        raise FileNotFoundError(f"No weight files found in {model_path}")

    print(f"Loading {len(weight_files)} weight file(s) as {dtype}...")

    for wf in weight_files:
        print(f"  Loading {wf}...")
        weights = jt.load(os.path.join(model_path, wf))

        # Convert to target dtype and load via setattr
        loaded_count = 0
        for key, value in weights.items():
            if isinstance(value, np.ndarray):
                value = jt.array(value).cast(dtype).stop_grad()
            else:
                value = value.cast(dtype).stop_grad()

            parts = key.split('.')
            param_name = parts[-1]
            try:
                module = model
                for part in parts[:-1]:
                    if part.isdigit():
                        module = module[int(part)]
                    else:
                        module = getattr(module, part)
                setattr(module, param_name, value)
                loaded_count += 1
            except (AttributeError, IndexError, TypeError):
                pass
        print(f"  Loaded {loaded_count}/{len(weights)} params")

        del weights
        jt.gc()

    # Conditionally tie lm_head weights with embed_tokens
    if config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight

    print(f"Loaded model from {model_path} in {dtype}")

    # Re-enable CUDA
    jt.flags.use_cuda = original_use_cuda
    jt.sync_all()
    jt.gc()

    return model
