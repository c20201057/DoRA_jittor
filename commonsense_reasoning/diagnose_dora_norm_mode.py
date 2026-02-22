#!/usr/bin/env python3
"""
Diagnose DoRA norm-denominator mode sensitivity in Jittor.

Why this script:
  In training we may keep LoRA params in fp32 for optimizer stability, but
  forward matmuls use fp16-cast weights. If DoRA denominator uses pure-fp32
  (weight + B@A) norm while forward uses fp16 path, norm_scale can jitter and
  amplify updates.

This script quantifies:
  1) norm denominator mismatch (fp32-denom vs fp16-consistent denom)
  2) norm_scale mismatch
  3) gradient norm and update-size differences over multiple steps

Run example:
  python diagnose_dora_norm_mode.py --steps 80 --hidden 1024 --rank 16
"""

import math
import argparse
import numpy as np

import jittor as jt


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seq_len", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--use_cuda", type=int, default=1)
    return parser.parse_args()


def scalar(v):
    return float(np.asarray(v.numpy()).reshape(-1)[0])


def make_init(hidden, rank):
    # Frozen base weight (fp16), trainable DoRA params in fp32.
    weight = jt.randn((hidden, hidden)).cast("float16").stop_grad()
    lora_a = (jt.randn((rank, hidden)) * 0.01).cast("float32")
    lora_b = (jt.randn((hidden, rank)) * 0.01).cast("float32")
    m = jt.norm(weight.float32(), p=2, dim=1, keepdim=True).cast("float32")
    lora_a.start_grad()
    lora_b.start_grad()
    m.start_grad()
    return weight, lora_a, lora_b, m


def dora_forward(weight, lora_a, lora_b, m, x, scaling, mode):
    """
    mode:
      - "fp32_denom": denominator uses pure-fp32 weight+delta norm
      - "fp16_consistent": denominator uses fp16-consistent weight+delta norm
    """
    prev_dtype = weight.dtype
    xh = x.cast(prev_dtype)
    scaling_fp16 = jt.array([scaling]).cast(prev_dtype).stop_grad()

    if mode == "fp32_denom":
        with jt.no_grad():
            new_w = weight.float32() + (lora_b @ lora_a) * float(scaling)
            denom = jt.norm(new_w, p=2, dim=1).cast(prev_dtype)
    else:
        with jt.no_grad():
            new_w = weight.cast(prev_dtype) + (lora_b.cast(prev_dtype) @ lora_a.cast(prev_dtype)) * scaling_fp16
            denom = jt.norm(new_w.float32(), p=2, dim=1).cast(prev_dtype)

    eps = jt.array([1e-6]).cast(prev_dtype).stop_grad()
    denom = jt.maximum(denom, eps)
    norm_scale = m.cast(prev_dtype).view(-1) / denom

    # DoRA output path (same for both modes)
    org = jt.nn.linear(xh, weight)
    lin = jt.nn.linear(xh, weight)
    lora_out = jt.nn.linear(jt.nn.linear(xh, lora_a.cast(prev_dtype)), lora_b.cast(prev_dtype))
    y = org - lin + norm_scale * lin + norm_scale * lora_out * scaling_fp16
    return y, denom, norm_scale


def surrogate_loss(y):
    # Surrogate CE-like gradient target on last dim
    hidden = y.shape[-1]
    flat = y.reshape(-1, hidden)
    with jt.no_grad():
        probs = jt.nn.softmax(flat.float32(), dim=-1)
        target = jt.zeros(probs.shape).float32()
        target[:, 0] = 1.0
        ce_grad = (probs - target) / float(flat.shape[0])
    g = ce_grad.cast("float16").stop_grad()
    return (flat * g).sum()


def adam_like_update(p, g, m1, v1, lr, b1=0.9, b2=0.999, eps=1e-8):
    m1.update(b1 * m1 + (1.0 - b1) * g)
    v1.update(b2 * v1 + (1.0 - b2) * g * g)
    p.update(p - lr * m1 / (jt.sqrt(v1) + eps))


def main():
    args = get_args()
    jt.flags.use_cuda = int(args.use_cuda)
    jt.set_seed(int(args.seed))

    hidden = args.hidden
    rank = args.rank
    scaling = 16.0 / max(1, rank)

    w_a, a_a, b_a, m_a = make_init(hidden, rank)
    w_b, a_b, b_b, m_b = w_a, a_a.clone(), b_a.clone(), m_a.clone()
    a_b.start_grad()
    b_b.start_grad()
    m_b.start_grad()

    # Simple Adam-like states for controlled comparison
    states = {}
    for tag, params in [("a", (a_a, b_a, m_a)), ("b", (a_b, b_b, m_b))]:
        states[tag] = []
        for p in params:
            states[tag].append((jt.zeros_like(p).stop_grad(), jt.zeros_like(p).stop_grad()))

    print("=" * 72)
    print("DoRA norm-mode diagnosis")
    print(f"steps={args.steps}, hidden={hidden}, rank={rank}, batch={args.batch}, seq_len={args.seq_len}")
    print(f"lr={args.lr}, scaling={scaling:.4f}, cuda={jt.flags.use_cuda}")
    print("=" * 72)

    for step in range(1, args.steps + 1):
        x = jt.randn((args.batch, args.seq_len, hidden)).cast("float16")

        y1, d1, s1 = dora_forward(w_a, a_a, b_a, m_a, x, scaling, mode="fp32_denom")
        y2, d2, s2 = dora_forward(w_b, a_b, b_b, m_b, x, scaling, mode="fp16_consistent")

        l1 = surrogate_loss(y1)
        l2 = surrogate_loss(y2)

        g1 = jt.grad(l1, [a_a, b_a, m_a])
        g2 = jt.grad(l2, [a_b, b_b, m_b])
        jt.sync_all()

        # Metrics
        denom_rel = scalar(((d1.float32() - d2.float32()).abs() / (d2.float32().abs() + 1e-6)).mean())
        scale_rel = scalar(((s1.float32() - s2.float32()).abs() / (s2.float32().abs() + 1e-6)).mean())
        grad_norm_a = math.sqrt(sum(scalar((gi.float32() * gi.float32()).sum()) for gi in g1))
        grad_norm_b = math.sqrt(sum(scalar((gi.float32() * gi.float32()).sum()) for gi in g2))
        ns_max_a = scalar(s1.float32().abs().max())
        ns_max_b = scalar(s2.float32().abs().max())

        # Update
        for p, g, (m1, v1) in zip((a_a, b_a, m_a), g1, states["a"]):
            adam_like_update(p, g.float32(), m1, v1, args.lr)
        for p, g, (m1, v1) in zip((a_b, b_b, m_b), g2, states["b"]):
            adam_like_update(p, g.float32(), m1, v1, args.lr)

        if step <= 5 or step % 10 == 0:
            print(
                f"step={step:4d} | "
                f"loss_a={scalar(l1): .5f} loss_b={scalar(l2): .5f} | "
                f"grad_a={grad_norm_a: .4f} grad_b={grad_norm_b: .4f} | "
                f"denom_rel={denom_rel: .4e} scale_rel={scale_rel: .4e} | "
                f"ns_max_a={ns_max_a: .4f} ns_max_b={ns_max_b: .4f}"
            )

    print("=" * 72)
    print("Done. If denom_rel/scale_rel remain non-trivial and mode A is noisier,")
    print("the fp32-denominator mismatch is a likely instability source.")
    print("=" * 72)


if __name__ == "__main__":
    main()

