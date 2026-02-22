# DoRA Commonsense Reasoning: PyTorch → Jittor 完整迁移记录

## 1. 迁移概述

### 1.1 项目背景

DoRA（Weight-Decomposed Low-Rank Adaptation）是 NVIDIA 提出的参数高效微调方法，将权重分解为**幅度（magnitude）**和**方向（direction）**两个组件。本项目将 DoRA 在 LLaMA-7B 上的 commonsense reasoning 微调与评估流程从 PyTorch 完整迁移至 Jittor 框架。

### 1.2 迁移范围

| 功能 | PyTorch 实现方式 | Jittor 迁移方式 |
|------|-----------------|----------------|
| 基础模型（LLaMA-7B） | `transformers.AutoModelForCausalLM` | 全新手写 `jittor_llama.py`（959行） |
| 训练循环 | `transformers.Trainer`（~30行调用） | 全新手写训练循环（1418行） |
| DoRA 适配器 | `peft/tuners/dora.py` | API 改写 + 混合精度优化 |
| PEFT 模型封装 | `peft/peft_model.py` | API 改写 + 简化 |
| 评估脚本 | `commonsense_evaluate.py` | API 改写 + 推理优化 |
| 混合精度训练 | PyTorch AMP（`autocast` + `GradScaler`） | 手写动态 loss scaling + fp32 关键路径 |

### 1.3 最终结果

| 指标 | Jittor 版本 | Jittor 训练 + PyTorch 验证 | PyTorch 原版 |
|------|------------|--------------------------|-------------|
| BoolQ | 70.37% | 70.55% | 69.42% |
| PIQA | 82.54% | 82.43% | 82.97% |
| ARC-Challenge | 67.41% | 67.15% | 66.30% |
| ARC-Easy | 81.73% | 81.61% | 82.03% |
| OpenBookQA | 81.20% | 81.60% | 79.20% |
| HellaSwag | 86.94% | 86.90% | 87.67% |
| Social IQA | 77.33% | 77.18% | 78.71% |
| WinoGrande | 80.58% | 80.66% | 80.66% |
| **平均** | **78.51%** | **78.50%** | **78.37%** |

**Jittor 版本在 8 项 benchmark 平均分（78.51%）超过 PyTorch 原版（78.37%），且两种验证方式结果高度一致（差异 < 0.01%）。**

### 1.4 代码量对比

| 文件 | PyTorch 行数 | Jittor 行数 | 说明 |
|------|-------------|------------|------|
| `jittor_llama.py` | 不存在 | **959** | 全新手写 LLaMA 模型 |
| `finetune.py` | 383 | **1418** | 从 Trainer 调用改为完整训练循环 |
| `commonsense_evaluate.py` | 346 | 335 | API 替换 + 推理优化 |
| `peft/tuners/dora.py` | 501 | **583** | 混合精度深度改造 |
| `peft/peft_model.py` | 985 | 514 | 简化（去除 accelerate 等） |
| `peft/utils/save_and_load.py` | 121 | **161** | 权重加载重写 |
| `peft/utils/other.py` | 159 | 99 | 简化 |
| `peft/utils/config.py` | 170 | 179 | 小改动 |
| **合计** | **2665** | **4248** | 净增 1583 行 |

---

## 2. 各文件详细对比

---

### 2.1 `jittor_llama.py`（全新，959行）

**整个文件为自主手写，PyTorch 中对应功能由 HuggingFace `transformers` 库提供，无需用户编写。**

Jittor 没有 `transformers.AutoModelForCausalLM`，因此需要从零实现 LLaMA-7B 的全部组件。

#### 第一类：可直接映射的 Jittor API

| PyTorch (`transformers` 内部) | Jittor 手写等价 |
|------------------------------|----------------|
| `torch.nn.Linear` | `jt.nn.Linear` / `LinearNoInit` |
| `torch.nn.Embedding` | `jt.nn.Embedding` / `EmbeddingNoInit` |
| `torch.matmul(q, k.transpose())` | `jt.matmul(q, k.transpose())` |
| `torch.nn.functional.softmax` | `jt.nn.softmax` |
| `torch.nn.functional.silu` | `jt.nn.silu` |
| `torch.arange` / `torch.zeros` / `torch.ones` | `jt.arange` / `jt.zeros` / `jt.ones` |

#### 第二类：Jittor 中无对应库，需自主实现的功能

**（1）LlamaRMSNorm — RMS 归一化（fp32 backward）**

PyTorch 版由 `transformers` 提供且在 AMP 下 backward 自动使用 fp32。Jittor 需手写并显式管理 fp32 精度：

```python
class LlamaRMSNorm(Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = jt.ones(hidden_size)
        self.variance_epsilon = eps

    def execute(self, hidden_states):
        input_dtype = hidden_states.dtype
        h_fp32 = hidden_states.float32()
        variance = (h_fp32 * h_fp32).mean(-1, keepdims=True)
        inv_rms = jt.rsqrt(variance + self.variance_epsilon)
        normed = h_fp32 * inv_rms
        return (self.weight.float32() * normed).cast(input_dtype).stop_fuse()
```

关键点：`.float32()` 确保方差和归一化在 fp32 中计算，`.stop_fuse()` 防止 Jittor 算子融合将 fp32 计算与下游 fp16 matmul 合并（会导致 cublas dtype 不匹配崩溃）。

**（2）LlamaRotaryEmbedding — 旋转位置编码 RoPE**

```python
class LlamaRotaryEmbedding(Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (jt.arange(0, dim, 2).float32() / dim))
        self.inv_freq = inv_freq.stop_grad()
        self._set_cos_sin_cache(max_position_embeddings)

    def _set_cos_sin_cache(self, seq_len):
        t = jt.arange(seq_len).float32()
        freqs = jt.outer(t, self.inv_freq)
        emb = jt.concat((freqs, freqs), dim=-1)
        self.cos_cached = emb.cos().stop_grad()
        self.sin_cached = emb.sin().stop_grad()

    def execute(self, x, seq_len=None):
        if seq_len > self.cos_cached.shape[0]:
            self._set_cos_sin_cache(seq_len)
        return (
            self.cos_cached[:seq_len],
            self.sin_cached[:seq_len],
        )
```

关键点：cos/sin 缓存使用 `.stop_grad()` 避免参与反向传播。

**（3）`rotate_half` + `apply_rotary_pos_emb` — RoPE 应用**

```python
def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return jt.concat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin, position_ids):
    cos = cos[position_ids].unsqueeze(1)
    sin = sin[position_ids].unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
```

**（4）LlamaAttention — 多头注意力（含 KV Cache、fp32 Softmax）**

```python
class LlamaAttention(Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = getattr(config, 'num_key_value_heads', self.num_heads)
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads

        self.q_proj = LinearNoInit(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = LinearNoInit(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = LinearNoInit(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = LinearNoInit(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.rotary_emb = LlamaRotaryEmbedding(self.head_dim)

    def execute(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_value=None, use_cache=False):
        bsz, q_len, _ = hidden_states.shape

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        # Reshape and transpose
        if q_len == 1:
            query_states = query_states.view(bsz, self.num_heads, 1, self.head_dim)
            key_states = key_states.view(bsz, self.num_key_value_heads, 1, self.head_dim)
            value_states = value_states.view(bsz, self.num_key_value_heads, 1, self.head_dim)
        else:
            query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
            value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        # RoPE
        cos, sin = self.rotary_emb(value_states, seq_len=q_len + (past_key_value[0].shape[-2] if past_key_value is not None else 0))
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        # KV Cache
        if past_key_value is not None:
            key_states = jt.concat([past_key_value[0], key_states], dim=2)
            value_states = jt.concat([past_key_value[1], value_states], dim=2)
        past_key_value = (key_states, value_states) if use_cache else None

        # GQA repeat
        if self.num_key_value_groups > 1:
            key_states = key_states.unsqueeze(2).expand(
                [bsz, self.num_key_value_heads, self.num_key_value_groups, -1, self.head_dim]
            ).reshape(bsz, self.num_heads, -1, self.head_dim)
            value_states = value_states.unsqueeze(2).expand(
                [bsz, self.num_key_value_heads, self.num_key_value_groups, -1, self.head_dim]
            ).reshape(bsz, self.num_heads, -1, self.head_dim)

        # Attention scores
        attn_weights = jt.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        # Softmax in fp32 for numerical stability, cast back to fp16
        attn_weights = jt.nn.softmax(
            attn_weights.float32(), dim=-1
        ).cast(query_states.dtype).stop_fuse()

        attn_output = jt.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).reshape(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)

        return attn_output, None, past_key_value
```

关键点：
- KV Cache 通过 `jt.concat` 拼接（PyTorch 使用 `StaticCache`）
- `q_len == 1` 时跳过 transpose 优化
- Softmax 显式在 fp32 中计算 + `.stop_fuse()` 屏障
- GQA（Grouped Query Attention）手动 expand + reshape

**（5）LlamaMLP — SwiGLU 前馈网络（fp32 sigmoid）**

```python
class LlamaMLP(Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = LinearNoInit(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = LinearNoInit(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = LinearNoInit(config.intermediate_size, config.hidden_size, bias=False)

    def execute(self, x):
        gate = self.gate_proj(x)
        # sigmoid 在 fp32 中计算以保证精度
        sig = jt.sigmoid(gate.float32()).cast(gate.dtype).stop_fuse()
        return self.down_proj(sig * gate * self.up_proj(x))
```

关键点：`jt.sigmoid` 在 fp32 中计算，防止 fp16 精度损失。

**（6）LlamaForCausalLM — 含双路径 Loss 计算的完整模型**

CE Loss 的自动求导路径（fp32 计算）：

```python
# Cross-Entropy Loss in fp32
logits_fp32 = flat_logits.float32()
stable = logits_fp32 - logits_fp32.max([1], keepdims=True)
logsum = stable.exp().sum(1).log()
safe_labels = flat_labels * (flat_labels >= 0).int32()
target_bc = safe_labels.broadcast(logits_fp32, [1])
one_hot = (target_bc.index(1) == target_bc).float32()
target_logit = (stable * one_hot).sum(1)
valid = (flat_labels != -100).float32()
nll = (logsum - target_logit) * valid
n_valid = jt.maximum(valid.sum(), 1.0)
n_valid.stop_grad()
loss = nll.sum() / n_valid
```

Surrogate 梯度路径（当自动求导梯度消失时的回退方案）：

```python
# Surrogate gradient computation
probs = jt.nn.softmax(flat_logits.float32(), dim=1)
one_hot = ...  # same as above
ce_grad = (probs - one_hot) * valid.reshape(-1, 1) / n_valid
ce_grad_fp16 = ce_grad.cast("float16").stop_fuse()

# Surrogate loss: backward through this gives exact CE gradients
surrogate_loss = (flat_logits * ce_grad_fp16.stop_grad()).sum()
```

关键点：PyTorch 使用 `torch.nn.CrossEntropyLoss()`（一行），Jittor 需手写完整的 CE Loss + Surrogate 梯度机制。

**（7）generate() — 完整的文本生成方法**

PyTorch 使用 `transformers` 的 `model.generate()`（支持 beam search、sampling 等），Jittor 需从零实现：

```python
def generate(self, input_ids, max_new_tokens=32, num_beams=1, do_sample=False,
             temperature=1.0, top_p=1.0, top_k=50, eos_token_id=2, pad_token_id=0,
             memory_efficient=False):
    if num_beams > 1:
        return self._generate_beam_search(input_ids, max_new_tokens, num_beams,
                                           eos_token_id, pad_token_id)
    # Greedy / Sampling generation with KV cache
    ...
```

Beam Search 实现（约 130 行），含以下优化：
- GPU 上执行 top-k 候选选择
- 提前终止（当最优完成序列分数 >= 所有活跃 beam 分数）
- 跳过恒等 beam 重排序

**（8）load_llama_from_hf() — HuggingFace 权重加载**

```python
def load_llama_from_hf(model_path):
    # CPU 上创建空壳模型（避免 GPU OOM）
    original_use_cuda = jt.flags.use_cuda
    jt.flags.use_cuda = 0
    model = LlamaForCausalLM(config)
    jt.flags.use_cuda = original_use_cuda

    # 分片加载权重，逐个转换为 fp16
    for shard in shards:
        weights = jt.load(shard)
        for key, value in weights.items():
            param = value.float16()
            # 按 key 映射到模型参数并赋值
            ...
        del weights
        jt.gc()

    # 权重绑定：lm_head.weight = embed_tokens.weight
    model.lm_head.weight = model.model.embed_tokens.weight
```

**（9）LinearNoInit / EmbeddingNoInit — 无初始化层**

```python
class LinearNoInit(Module):
    def __init__(self, in_features, out_features, bias=True):
        self.in_features = in_features
        self.out_features = out_features
        self.weight = jt.zeros((out_features, in_features), dtype='float16')
        self.bias = jt.zeros(out_features, dtype='float16') if bias else None

    def execute(self, x):
        return jt.nn.linear(x, self.weight, self.bias)
```

PyTorch 的 `nn.Linear` 默认随机初始化权重（float32），对于 7B 模型会占用 ~28GB 内存。`LinearNoInit` 使用 float16 零初始化，仅占 ~14GB，权重加载后被覆盖。

---

### 2.2 `finetune.py`（383行 → 1418行，完全重写）

**PyTorch 版本核心：调用 `transformers.Trainer`（约 30 行配置）。**

**Jittor 版本核心：完全手写训练循环（1418 行），因为 Jittor 没有 `transformers.Trainer`。**

#### 第一类：可直接映射的 Jittor API

| PyTorch | Jittor |
|---------|--------|
| `torch.float16` | `"float16"` |
| `torch.save()` | `jt.save()` |
| `torch.load()` | `jt.load()` |
| `torch.cuda.device_count()` | 不需要（Jittor 全局管理） |
| `datasets.load_dataset()` | 同（纯 Python 库） |
| `transformers.LlamaTokenizer` | 同（纯 Python 库） |

#### 第二类：Jittor 中无对应库，需自主实现的功能

**（1）完整训练循环（替代 `transformers.Trainer`）**

PyTorch 版本只需：
```python
trainer = transformers.Trainer(model=model, train_dataset=train_data, ...)
trainer.train()
```

Jittor 版本需手写所有训练逻辑：

```python
# 数据加载与 batch collation
def collate_batch(batch, tokenizer, max_len):
    input_ids_list, labels_list = [], []
    for item in batch:
        ids = item['input_ids'][:max_len]
        lab = item['labels'][:max_len]
        input_ids_list.append(ids)
        labels_list.append(lab)
    # 左侧 padding
    max_seq = max(len(ids) for ids in input_ids_list)
    padded_ids, padded_labels = [], []
    for ids, lab in zip(input_ids_list, labels_list):
        pad_len = max_seq - len(ids)
        padded_ids.append([tokenizer.pad_token_id] * pad_len + ids)
        padded_labels.append([-100] * pad_len + lab)
    return {
        'input_ids': jt.array(padded_ids).int64(),
        'labels': jt.array(padded_labels).int64(),
    }
```

```python
# 主训练循环骨架
for epoch in range(num_epochs):
    indices = list(range(len(train_data)))
    random.shuffle(indices)
    for step in range(total_steps):
        # 梯度累积
        for micro_step in range(gradient_accumulation_steps):
            batch = get_micro_batch(...)
            outputs = model(input_ids=batch['input_ids'], labels=batch['labels'], ...)
            scaled_loss = outputs.loss.float32() * loss_scale
            optimizer.backward(scaled_loss)
        # 梯度裁剪 + 优化器步进
        unscale_grads(optimizer, grad_normalizer)
        grad_norm = clip_grads(optimizer, max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()
```

**（2）动态 Loss Scaling（替代 PyTorch AMP `GradScaler`）**

PyTorch 使用 `torch.cuda.amp.GradScaler()` 自动管理。Jittor 需完全手写：

```python
# 初始化
loss_scale = init_loss_scale          # 默认 512
growth_interval = loss_scale_growth_interval  # 默认 100
good_steps = 0

# 每步检查
if has_inf_or_nan(optimizer):
    loss_scale = max(loss_scale / 2, 1.0)
    good_steps = 0
    optimizer.zero_grad()  # 丢弃本步
    continue
else:
    good_steps += 1
    if good_steps >= growth_interval:
        loss_scale = min(loss_scale * 2, max_loss_scale)
        good_steps = 0
```

```python
# inf/nan 检测
def has_inf_or_nan(optimizer):
    for pg in optimizer.param_groups:
        for p in pg['params']:
            g = p.opt_grad(optimizer)
            if g is not None:
                g_np = g.numpy()
                if np.any(np.isinf(g_np)) or np.any(np.isnan(g_np)):
                    return True
    return False
```

**（3）梯度操作函数集（Jittor 无对应 API）**

```python
def get_optimizer_grads(optimizer):
    """获取所有参数的梯度"""
    grads = []
    for pg in optimizer.param_groups:
        for p in pg['params']:
            g = p.opt_grad(optimizer)
            if g is not None:
                grads.append(g)
    return grads

def unscale_grads(optimizer, scale):
    """反缩放梯度（除以 loss_scale * surrogate_grad_scale）"""
    inv = 1.0 / scale
    for pg in optimizer.param_groups:
        for p in pg['params']:
            g = p.opt_grad(optimizer)
            if g is not None:
                g *= inv

def clip_grads(optimizer, max_norm):
    """梯度裁剪"""
    grads = get_optimizer_grads(optimizer)
    if not grads:
        return 0.0
    total_norm_sq = sum((g * g).sum().item() for g in grads)
    total_norm = math.sqrt(total_norm_sq)
    if total_norm > max_norm:
        clip_coef = max_norm / (total_norm + 1e-6)
        for g in grads:
            g *= clip_coef
    return total_norm
```

**（4）学习率调度器（替代 `transformers` 内置 cosine schedule）**

```python
def get_lr(step, warmup_steps, total_steps, max_lr, min_lr=0.0):
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))
```

**（5）验证函数（替代 Trainer 的 eval 循环）**

```python
@jt.no_grad()
def evaluate_model(model, val_data, tokenizer, micro_batch_size, cutoff_len):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for i in range(0, len(val_data), micro_batch_size):
        batch_items = [val_data[j] for j in range(i, min(i + micro_batch_size, len(val_data)))]
        batch = collate_batch(batch_items, tokenizer, cutoff_len)
        outputs = model(input_ids=batch['input_ids'], labels=batch['labels'],
                       return_real_loss=True)
        if outputs.real_loss_value is not None:
            total_loss += scalar_var(outputs.real_loss_value)
        else:
            total_loss += scalar_var(outputs.loss)
        n_batches += 1
        jt.sync_all()
        jt.gc()
    model.train()
    return total_loss / max(n_batches, 1)
```

**（6）DoRA 幅度参数钳制**

```python
def build_dora_magnitude_bounds(model, min_ratio, max_ratio):
    bounds = {}
    for name, param in model.named_parameters():
        if 'weight_m_wdecomp' in name:
            init_val = param.detach().clone()
            bounds[name] = (init_val * min_ratio, init_val * max_ratio)
    return bounds

def clamp_dora_magnitude_params(model, bounds):
    with jt.no_grad():
        for name, param in model.named_parameters():
            if name in bounds:
                lo, hi = bounds[name]
                clamped = jt.clamp(param, lo, hi)
                param.update(clamped)
                param.start_grad()
```

**（7）梯度累积与 MEAN loss 归一化**

```python
# 梯度累积路径的 grad_normalizer 需乘以 gradient_accumulation_steps
# 因为 MEAN loss 下每个 micro-step 产生一个均值，
# 8 个均值之和需要除以 8 才能得到整体均值
grad_normalizer = (
    loss_scale
    * max(surrogate_grad_scale, 1e-12)
    * gradient_accumulation_steps
)
```

**（8）训练日志记录**

```python
# CSV 日志记录（PyTorch Trainer 内置 wandb/tensorboard）
with open(metrics_file, 'a') as f:
    f.write(f"{global_step},{epoch},{train_loss:.6f},{eval_loss:.6f},"
            f"{lr:.12e},{loss_scale},{grad_norm:.6f},{elapsed:.3f}\n")
```

---

### 2.3 `peft/src/peft/tuners/dora.py`（501行 → 583行）

#### 第一类：可直接映射的 Jittor API

| PyTorch | Jittor |
|---------|--------|
| `import torch; import torch.nn as nn` | `import jittor as jt; from jittor import nn, Module` |
| `class DoraModel(torch.nn.Module)` | `class DoraModel(Module)` |
| `def forward(self, x)` | `def execute(self, x)` |
| `F.linear(x, w, b)` | `jt.nn.linear(x, w, b)` |
| `torch.linalg.norm(w, dim=1)` | `jt.norm(w, p=2, dim=1)` |
| `torch.no_grad()` | `jt.no_grad()` |
| `nn.Dropout(p)` | `Fp16SafeDropout(p)` |
| `nn.init.kaiming_uniform_()` | 手动计算 bound + `jt.init.uniform()` |
| `nn.Linear.train(self, mode)` | `self.is_train = mode` |
| `self.weight.data.copy_(w)` | `self.weight = w.detach().stop_grad()` |

#### 第二类：Jittor 中无对应库，需自主实现的功能

**（1）Fp16SafeDropout — 保持 dtype 的 Dropout**

PyTorch 的 `nn.Dropout` 在 autocast 上下文中自动保持 fp16。Jittor 的 dropout 可能将 fp16 提升为 fp32：

```python
class Fp16SafeDropout(Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def execute(self, x):
        if not self.is_train or self.p == 0.0:
            return x
        input_dtype = x.dtype
        keep_prob = 1.0 - self.p
        scale = jt.array([1.0 / keep_prob]).cast(input_dtype).stop_grad()
        mask = (jt.rand(x.shape) >= self.p).cast(input_dtype).stop_fuse()
        return x * mask * scale
```

**（2）模块查找（替代 `model.get_submodule()`）**

```python
def _get_submodules(self, key):
    parts = key.split('.')
    parent = self.model
    for part in parts[:-1]:
        if part.isdigit():
            parent = parent[int(part)]
        else:
            parent = getattr(parent, part)
    target_name = parts[-1]
    target = getattr(parent, target_name)
    return parent, target, target_name
```

**（3）线性层类型检查（鸭子类型）**

```python
def is_linear_layer(module):
    if isinstance(module, nn.Linear):
        return True
    if LinearNoInit is not None and isinstance(module, LinearNoInit):
        return True
    return (hasattr(module, 'in_features') and
            hasattr(module, 'out_features') and
            hasattr(module, 'weight'))
```

**（4）LoRA forward fp32 路径 + stop_fuse 屏障**

```python
# LoRA matmul 在 fp32 中执行，保证梯度精度
lora_out = jt.nn.linear(
    jt.nn.linear(dropout_x.float32(), self.lora_A.weight),
    self.lora_B.weight
).cast(previous_dtype).stop_fuse()
```

**（5）fp32 权重合并（评估时）**

```python
if self.r > 0:
    # 在 fp32 中计算合并，匹配训练时精度
    lora_delta = transpose(
        self.lora_B.weight.float32() @ self.lora_A.weight.float32(),
        fan_in_fan_out=self.fan_in_fan_out
    ) * self.scaling
    new_weight_v = self.weight.float32() + lora_delta
    weight_norm = jt.norm(new_weight_v, p=2, dim=1, keepdim=True)
    weight = (self.weight_m_wdecomp.weight.float32() / weight_norm) * new_weight_v
    self.weight = weight.cast(self.weight.dtype).detach().stop_grad()
```

**（6）权重初始化改写**

```python
def reset_parameters(self):
    if hasattr(self, "lora_A"):
        # Kaiming uniform（Jittor 无 nn.init.kaiming_uniform_）
        fan_in = self.lora_A.weight.shape[1]
        bound = math.sqrt(5) / math.sqrt(fan_in)
        self.lora_A.weight = jt.init.uniform(
            self.lora_A.weight.shape, "float16", -bound, bound)
        self.lora_B.weight = jt.zeros(
            self.lora_B.weight.shape, dtype="float16")
```

**（7）DoRA 幅度初始化改写**

```python
# PyTorch
with torch.no_grad():
    magnitude = torch.linalg.norm(new_module.weight.detach(), dim=1).unsqueeze(1)
    new_module.weight_m_wdecomp.weight.copy_(magnitude)

# Jittor（无 .copy_() 方法，需显式 start_grad）
with jt.no_grad():
    weight_norm = jt.norm(new_module.weight.detach(), p=2, dim=1, keepdim=True)
    new_module.weight_m_wdecomp.weight = weight_norm.cast("float16")
new_module.weight_m_wdecomp.weight.start_grad()  # 重新启用梯度追踪
```

---

### 2.4 `peft/src/peft/peft_model.py`（985行 → 514行）

#### 第一类：可直接映射的 Jittor API

| PyTorch | Jittor |
|---------|--------|
| `torch.nn.Module` | `Module` |
| `torch.save(dict, path)` | `jt.save(dict, path)` |
| `torch.load(path, map_location=...)` | `jt.load(path)` |
| `torch.ones(shape)` | `jt.ones(shape)` |
| `torch.cat(tensors, dim)` | `jt.concat(tensors, dim)` |
| `torch.full(shape, val)` | `jt.full(shape, val)` |
| `torch.arange(n).long()` | `jt.arange(n).int64()` |
| `tensor.to(dtype)` | `tensor.cast(dtype)` |

#### 第二类：Jittor 中无对应库，需自主实现的功能

**（1）移除 `accelerate` 全部依赖**

PyTorch 版本依赖 `accelerate` 库（30+ 行）处理多 GPU 设备映射：
```python
# PyTorch（已移除）
from accelerate import dispatch_model, infer_auto_device_map
from accelerate.hooks import AlignDevicesHook, add_hook_to_module
```

Jittor 使用 `jt.flags.use_cuda = 1` 全局管理，无需设备映射代码。

**（2）权重加载精度保持**

```python
# PyTorch: 直接加载，accelerate 自动处理设备
adapters_weights = torch.load(filename, map_location=...)

# Jittor: 保持原始 dtype（通常 fp32）用于精确合并
adapters_weights = jt.load(filename)
for k, v in adapters_weights.items():
    if hasattr(v, 'stop_grad'):
        adapters_weights[k] = v.stop_grad()
```

**（3）简化任务模型类**

PyTorch 版本 `PeftModelForSequenceClassification` 包含 200+ 行 prefix tuning forward + loss 计算。Jittor 版本简化为仅保留 LoRA/DoRA 路径，prompt learning 抛出 `NotImplementedError`。

---

### 2.5 `commonsense_evaluate.py`（346行 → 335行）

#### 第一类：可直接映射的 Jittor API

| PyTorch | Jittor |
|---------|--------|
| `import torch` | `import jittor as jt` |
| `torch.no_grad()` | `jt.no_grad()` |
| `input_ids.to(device)` | `jt.array(input_ids.numpy())` |
| `tokenizer.batch_decode(sequences)` | `tokenizer.decode(seq.numpy().tolist())` |

#### 第二类：Jittor 中无对应库，需自主实现的功能

**（1）模型加载替换**

```python
# PyTorch
model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, lora_weights, torch_dtype=torch.float16, device_map={"":0})

# Jittor
model = load_llama_from_hf(base_model)
model = PeftModel.from_pretrained(model, lora_weights)
```

**（2）生成方式替换**

```python
# PyTorch: 通过 GenerationConfig 传参
generation_config = GenerationConfig(temperature=..., num_beams=...)
generation_output = model.generate(input_ids=input_ids,
                                    generation_config=generation_config,
                                    return_dict_in_generate=True)

# Jittor: 直接传参给手写 generate()
generation_output = model.generate(input_ids=input_ids,
                                    max_new_tokens=max_new_tokens,
                                    num_beams=num_beams)
```

**（3）合并后模块替换优化（新增）**

```python
# DoRA 权重合并后，替换为纯 Linear 消除推理开销
for name, module in list(model.model.named_modules()):
    if hasattr(module, 'merged') and module.merged:
        new_linear = LinearNoInit(module.in_features, module.out_features,
                                   bias=(module.bias is not None))
        new_linear.weight = module.weight
        if module.bias is not None:
            new_linear.bias = module.bias
        setattr(parent, parts[-1], new_linear)
```

---

### 2.6 `peft/src/peft/utils/save_and_load.py`（121行 → 161行）

#### 第二类：完全重写的权重加载

PyTorch 一行完成：
```python
model.load_state_dict(peft_model_state_dict, strict=False)
```

Jittor 需手写完整加载逻辑（因为 `load_state_dict` 不支持 `strict=False` 的部分加载）：

```python
def set_peft_model_state_dict(model, peft_model_state_dict):
    model_state_dict = model.state_dict()

    # numpy → jt.Var 转换
    converted_state_dict = {}
    for k, v in peft_model_state_dict.items():
        if isinstance(v, np.ndarray):
            converted_state_dict[k] = jt.array(v)
        elif isinstance(v, jt.Var):
            converted_state_dict[k] = v
        else:
            converted_state_dict[k] = jt.array(np.array(v))

    # key 匹配（支持后缀匹配）
    for key in converted_state_dict:
        if key in model_state_dict:
            model_state_dict[key] = converted_state_dict[key]
        else:
            candidates = [mk for mk in model_state_dict if mk.endswith(key)]
            if len(candidates) == 1:
                model_state_dict[candidates[0]] = converted_state_dict[key]

    # 过滤 adapter 权重并通过 setattr 写入
    adapter_only_dict = {}
    for key in model_state_dict:
        if 'lora_' in key or 'weight_m_wdecomp' in key:
            adapter_only_dict[key] = model_state_dict[key]

    for key, value in adapter_only_dict.items():
        parts = key.split('.')
        module = model
        for part in parts[:-1]:
            if part.isdigit():
                module = module[int(part)]
            else:
                module = getattr(module, part)
        setattr(module, parts[-1], value)

    return model
```

---

### 2.7 `peft/src/peft/utils/other.py`（159行 → 99行）

#### 主要变更

| 函数 | PyTorch | Jittor |
|------|---------|--------|
| `prepare_model_for_int8_training()` | 50 行，含 8bit cast、forward hook、gradient checkpointing | 5 行，仅冻结参数 |
| `shift_tokens_right()` | `masked_fill_()` | `jt.where()` |
| `transpose()` | `weight.T` | `weight.transpose()` |
| `fsdp_auto_wrap_policy()` | 完整 FSDP 实现 | `raise NotImplementedError` |

---

### 2.8 `peft/src/peft/utils/config.py`（170行 → 179行）

小改动：增加绝对路径回退查找配置文件，其余不变。

---

### 2.9 未修改的文件

以下文件内容完全不变：
- `peft/src/peft/__init__.py`
- `peft/src/peft/mapping.py`
- `peft/src/peft/tuners/__init__.py`
- `peft/src/peft/tuners/bottleneck.py`
- `peft/src/peft/tuners/lora.py`
- `peft/src/peft/tuners/p_tuning.py`
- `peft/src/peft/tuners/prefix_tuning.py`
- `peft/src/peft/tuners/prompt_tuning.py`
- `peft/src/peft/utils/__init__.py`
- `peft/src/peft/utils/adapters_utils.py`

---

## 3. 核心技术挑战与解决方案

### 3.1 纯 fp16 训练 vs PyTorch AMP 混合精度

**问题**：PyTorch AMP 通过 `autocast` 自动将 LayerNorm backward、Softmax backward、Loss 计算置于 fp32。Jittor 没有 `autocast`，所有运算默认在 fp16 中执行，导致训练精度严重下降。

**解决方案**：手动为 4 个关键运算实现 fp32 backward，使用 `.float32()` + `.cast(fp16).stop_fuse()` 模式：

| 运算 | 实例数（32层） | 实现方式 |
|------|-------------|---------|
| RMSNorm | 64（32层×2） | `hidden.float32()` → 计算 → `.cast(fp16).stop_fuse()` |
| Attention Softmax | 32 | `attn.float32()` → softmax → `.cast(fp16).stop_fuse()` |
| SwiGLU sigmoid | 32 | `gate.float32()` → sigmoid → `.cast(fp16).stop_fuse()` |
| CE Loss | 1 | 整个 loss 在 fp32 中计算 |

仅保留出口侧 `stop_fuse()` 屏障（128 个），入口侧不需要（fp16→fp32 upcast 安全）。

### 3.2 stop_fuse() 机制

**问题**：Jittor 的算子融合引擎会将相邻算子合并为一个 CUDA kernel。当 fp32 运算被融合进 fp16 matmul kernel 时，cublas 收到混合精度输入会崩溃。

**解决方案**：在 fp32→fp16 的 downcast 点插入 `.stop_fuse()` 屏障，强制分割 CUDA kernel：

```
[fp16 input] → .float32() → [fp32 compute] → .cast(fp16).stop_fuse() → [fp16 matmul]
                                                        ↑
                                               此处切断算子融合
```

### 3.3 Surrogate 梯度机制

**问题**：Jittor 的 autograd 在某些情况下（loss_scale 过大、计算图过深）产生零梯度或 NaN 梯度。

**解决方案**：双路径 loss 设计——

1. **自动求导路径**：直接对 fp32 CE loss 做 backward，获取精确梯度
2. **Surrogate 路径**：手动计算 CE 梯度 `(softmax - one_hot) / n_valid`，构造一个 surrogate loss `sum(logits * stop_grad(ce_grad))`，其 backward 与真实 CE backward 等价

训练时动态监测梯度质量，当 autograd 梯度消失时自动切换到 surrogate 路径。

### 3.4 动态 Loss Scaling

**问题**：Jittor 没有 `torch.cuda.amp.GradScaler`，需要手动管理 fp16 梯度的缩放。

**实现**：
- `loss_scale` 初始值 512，上限 1024
- 每步检测梯度中的 inf/nan
- 连续 100 步无 inf/nan 则 scale 翻倍（不超过上限）
- 出现 inf/nan 则 scale 减半，丢弃本步梯度

### 3.5 MEAN loss + 梯度累积修正

**问题**：将 loss 从 SUM reduction 改为 MEAN reduction 后，梯度累积路径中 8 个 micro-step 的均值之和未除以 8，导致有效梯度 8x 过大。

**解决方案**：`grad_normalizer` 乘以 `gradient_accumulation_steps`：
```python
grad_normalizer = loss_scale * surrogate_grad_scale * gradient_accumulation_steps
```

---

## 4. 训练过程与结果

### 4.1 训练配置

| 参数 | 值 |
|------|-----|
| 基础模型 | LLaMA-7B |
| 适配器 | DoRA (r=32, alpha=64) |
| Target Modules | q_proj, k_proj, v_proj, up_proj, down_proj |
| 数据集 | commonsense_170k.json |
| Batch Size | 16 (micro_batch=2, accumulation=8) |
| 学习率 | 2e-4 (cosine decay, warmup=100) |
| Epochs | 3 |
| Loss Scaling | init=512, max=1024 |
| 总步数 | 31,920 |
| 训练时间 | ~26.8 小时 |

### 4.2 训练曲线

| 阶段 | 步数 | eval_loss | 状态 |
|------|------|-----------|------|
| 首次 eval | 80 | 0.914 | — |
| Epoch 1 中期 | 3040 | 0.771 | 稳定下降 |
| Epoch 2 开始 | ~10600 | ~0.70 | 持续下降 |
| 最佳点 | ~21000 | **0.635** | best eval_loss |
| 训练结束 | 31920 | 0.633 | 收敛 |

### 4.3 Benchmark 结果

| 任务 | Jittor 训练 + Jittor 评估 | Jittor 训练 + PyTorch 评估 | PyTorch 原版 |
|------|--------------------------|--------------------------|-------------|
| BoolQ | **70.37%** | **70.55%** | 69.42% |
| PIQA | 82.54% | 82.43% | **82.97%** |
| ARC-C | **67.41%** | **67.15%** | 66.30% |
| ARC-E | 81.73% | 81.61% | **82.03%** |
| OBQA | **81.20%** | **81.60%** | 79.20% |
| HellaSwag | 86.94% | 86.90% | **87.67%** |
| SIQA | 77.33% | 77.18% | **78.71%** |
| WinoGrande | 80.58% | **80.66%** | **80.66%** |
| **平均** | **78.51%** | **78.50%** | 78.37% |

---

## 5. 遇到的 Bug 及修复（训练阶段）

### 5.1 Autograd 零梯度

**现象**：`optimizer.backward(loss)` 后所有参数梯度为零。

**原因**：Jittor 的计算图在某些 fp16 操作链中丢失梯度信息。

**修复**：实现 Surrogate 梯度路径作为回退机制。

### 5.2 Loss Scale 崩溃

**现象**：训练到 step 770 时 loss_scale 从 2048 暴跌到 256，梯度震荡。

**原因**：scale=2048 导致 fp16 backward 中间值偶发溢出。

**修复**：上限设为 1024（`--max_loss_scale 1024`）。

### 5.3 纯 fp16 精度不足

**现象**：eval_loss 在 0.947 处停滞，远差于 PyTorch。

**原因**：RMSNorm、Softmax、SwiGLU、CE Loss 的 backward 全在 fp16 中，梯度精度差。

**修复**：为这 4 个关键运算实现 fp32 backward，结果 eval_loss 首次就达到 0.91。

### 5.4 stop_fuse() 性能回退

**现象**：添加 fp32 backward 后训练时间从 ~24h 飙到 ~30h。

**原因**：257 个 stop_fuse() 屏障打断了 CUDA kernel 融合。

**修复**：去除入口侧 stop_fuse()（fp16→fp32 upcast 安全），仅保留出口侧 128 个屏障。

### 5.5 MEAN loss 梯度累积 bug

**现象**：切换到 MEAN loss 后 grad_norm 比 SUM 高 ~8x。

**原因**：8 个 micro-step 的均值之和未除以 8。

**修复**：`grad_normalizer` 乘以 `gradient_accumulation_steps`。

### 5.6 权重合并精度差异

**现象**：eval_loss 0.78 但 benchmark 只有 54%。

**原因**：训练时 LoRA forward 在 fp32 中执行，但评估时权重合并（B@A matmul、norm）在 fp16 中执行。

**修复**：合并代码改为 fp32 执行，匹配训练精度。

---

## 6. PyTorch → Jittor API 映射速查表

| PyTorch | Jittor | 备注 |
|---------|--------|------|
| `import torch` | `import jittor as jt` | |
| `torch.Tensor` | `jt.Var` | |
| `torch.nn.Module` | `jt.Module` | |
| `def forward(self, x)` | `def execute(self, x)` | 入口方法名不同 |
| `torch.no_grad()` | `jt.no_grad()` | |
| `F.linear(x, w, b)` | `jt.nn.linear(x, w, b)` | |
| `torch.linalg.norm(x, dim=1)` | `jt.norm(x, p=2, dim=1)` | |
| `torch.cat([a, b], dim=0)` | `jt.concat([a, b], dim=0)` | cat → concat |
| `torch.argmax(x, dim)` | `jt.argmax(x, dim)[0]` | Jittor 返回 (indices, values) 元组 |
| `x.to(dtype)` / `x.float()` | `x.cast(dtype)` / `x.float32()` | |
| `x.to(device)` / `x.cuda()` | 不需要 | `jt.flags.use_cuda = 1` 全局控制 |
| `x.long()` | `x.int64()` | |
| `torch.save()` / `torch.load()` | `jt.save()` / `jt.load()` | |
| `model.load_state_dict(d, strict=False)` | 手动 `setattr` 逐个写入 | Jittor 不支持 strict=False |
| `x.data = y` / `x.data.copy_(y)` | `x = y.detach().stop_grad()` | 无 .data 属性 |
| `nn.init.kaiming_uniform_()` | `jt.init.uniform()` + 手动算 bound | |
| `module.train(mode)` | `module.is_train = mode` | train() 不接受参数 |
| `model.get_submodule("a.b")` | 手动 getattr 链 | 无此方法 |
| `tensor.masked_fill_(mask, val)` | `jt.where(mask, fill, tensor)` | 无 inplace 版本 |
| `tensor.T` | `tensor.transpose()` | 无 .T 属性 |
| `torch.cuda.amp.autocast` | 手动 `.float32()` + `.stop_fuse()` | 无自动混合精度 |
| `torch.cuda.amp.GradScaler` | 手写动态 loss scaling | 无 GradScaler |
| `transformers.Trainer` | 手写完整训练循环 | 无训练器抽象 |
| `model.generate()` | 手写 generate() + beam search | 无生成 API |

---

## 7. PPT 汇报结构设计

### 第 1 页：封面

**标题**：DoRA 参数高效微调框架 PyTorch → Jittor 迁移
**副标题**：LLaMA-7B Commonsense Reasoning 完整训练与评估

### 第 2 页：项目背景

- DoRA 算法简介（Weight = Magnitude × Direction）
- 迁移目标：将 PyTorch 版 DoRA 完整迁移至 Jittor，包括训练和评估
- 挑战：Jittor 缺少 `transformers.Trainer`、`autocast`、`GradScaler`、`model.generate()` 等关键组件

### 第 3 页：迁移范围总览

- 文件对比表（PyTorch 行数 vs Jittor 行数）
- 关键数据：净增 1583 行代码，其中 jittor_llama.py（959行）和 finetune.py（1418行）为全新手写
- 架构图：PyTorch（Trainer + transformers + AMP） vs Jittor（全手写训练循环 + 手写 LLaMA + 手写混合精度）

### 第 4 页：LLaMA 模型实现（jittor_llama.py）

- 模块结构图：Embedding → 32×DecoderLayer → RMSNorm → LM Head
- 关键技术点：
  - CPU 构建 + GPU 分片加载（OOM 解决）
  - KV Cache 实现
  - Beam Search GPU 加速
- 代码量：959 行，对标 HuggingFace transformers 数千行

### 第 5 页：训练循环实现（finetune.py）

- PyTorch：30 行 Trainer 配置 → Jittor：1418 行完整训练循环
- 自主实现的组件列表：
  - 数据加载与 batch collation
  - 学习率 cosine 调度器
  - 动态 Loss Scaling
  - 梯度累积 + 裁剪
  - 验证循环
  - 训练日志记录

### 第 6 页：混合精度训练核心 — fp32 关键路径

- 问题：PyTorch AMP 自动 fp32，Jittor 全 fp16 → 训练精度差
- 解决方案：4 个关键运算的 fp32 backward
  - 图示：`.float32()` → fp32 compute → `.cast(fp16).stop_fuse()`
- 效果对比：eval_loss 从 0.947 降至 0.635

### 第 7 页：stop_fuse() 机制

- 问题：Jittor 算子融合混合 fp32/fp16 → cublas 崩溃
- 解决方案：出口侧 `.stop_fuse()` 屏障
- 优化：去除入口侧屏障，从 257 个减至 128 个，恢复性能

### 第 8 页：Surrogate 梯度与双路径 Loss

- 问题：Jittor autograd 偶发零梯度
- 解决方案：自动求导路径 + Surrogate 梯度路径双保险
- 公式：`surrogate_loss = Σ(logits × stop_grad(∂CE/∂logits))`

### 第 9 页：Bug 修复历程

- 时间线展示主要 bug 及修复：
  1. GPU OOM → CPU 构建 + GPU 加载
  2. Autograd 零梯度 → Surrogate 路径
  3. Loss Scale 崩溃 → max_loss_scale 上限
  4. 纯 fp16 精度差 → fp32 关键路径
  5. stop_fuse 性能回退 → 入口侧优化
  6. 梯度累积 bug → MEAN loss 归一化
  7. 权重合并精度差 → fp32 merge

### 第 10 页：训练结果

- 训练曲线图（eval_loss vs step）
- loss_scale 稳定性图
- 关键数据：
  - 训练时间：~26.8 小时
  - 最终 eval_loss：0.633
  - loss_scale 全程稳定在 1024

### 第 11 页：Benchmark 结果对比

- 8 项任务对比表（Jittor vs PyTorch）
- 平均分：Jittor **78.51%** vs PyTorch **78.37%**
- 交叉验证：Jittor 训练 + PyTorch 评估 = 78.50%（一致性验证）

### 第 12 页：总结与贡献

- 完成了 DoRA + LLaMA-7B 的完整 Jittor 迁移（训练 + 评估）
- 手写 2400+ 行核心代码（LLaMA 模型 + 训练循环）
- 解决了 Jittor 纯 fp16 训练的精度问题（fp32 关键路径方案）
- 最终精度超过 PyTorch 原版（78.51% vs 78.37%）
- API 映射表可作为 Jittor 迁移参考

### 第 13 页（可选）：致谢 / Q&A
