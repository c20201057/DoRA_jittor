#!/usr/bin/env python3
"""
Diagnose surrogate CE-gradient quantization error in fp16.

Motivation:
  CE gradient per row should satisfy sum_j grad_j = 0 exactly. After fp16 cast,
  this property may drift, introducing a logit-shift bias and instability.

This script reports, for multiple surrogate scales:
  - L2 relative error vs float32 CE gradient
  - row-sum absolute bias (mean / max)
  - non-zero rate after fp16 quantization
  - effect of zero-sum re-projection

Run:
  python diagnose_surrogate_quantization.py --tokens 256 --vocab 32000
"""

import argparse
import numpy as np
import jittor as jt


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--vocab", type=int, default=32000)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--use_cuda", type=int, default=1)
    p.add_argument("--temperature", type=float, default=1.0)
    return p.parse_args()


def s(v):
    return float(np.asarray(v.numpy()).reshape(-1)[0])


def main():
    args = get_args()
    jt.flags.use_cuda = int(args.use_cuda)
    jt.set_seed(int(args.seed))

    t = args.tokens
    v = args.vocab
    temp = max(1e-6, float(args.temperature))

    logits = jt.randn((t, v)).float32() / temp
    labels = jt.randint(0, v, shape=(t,)).int32()

    probs = jt.nn.softmax(logits, dim=-1)
    lbl_bc = labels.broadcast(logits, [1])
    one_hot = (lbl_bc.index(1) == lbl_bc).float32()
    ce_grad = (probs - one_hot) / float(t)  # float32 ground truth surrogate gradient

    print("=" * 72)
    print("Surrogate quantization diagnosis")
    print(f"tokens={t}, vocab={v}, temperature={temp}, cuda={jt.flags.use_cuda}")
    print("=" * 72)

    scales = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    for scale in scales:
        q = (ce_grad * scale).cast("float16")
        q_unscaled = q.float32() / scale

        # Without projection
        diff = q_unscaled - ce_grad
        l2_rel = s(jt.sqrt((diff * diff).sum()) / (jt.sqrt((ce_grad * ce_grad).sum()) + 1e-12))
        row_sum = q_unscaled.sum(1).abs()
        row_sum_mean = s(row_sum.mean())
        row_sum_max = s(row_sum.max())
        nz_rate = s((q != 0).float32().mean())

        # With zero-sum projection
        row_bias = q_unscaled.sum(1, keepdims=True) / float(v)
        q_proj = q_unscaled - row_bias
        diff_p = q_proj - ce_grad
        l2_rel_p = s(jt.sqrt((diff_p * diff_p).sum()) / (jt.sqrt((ce_grad * ce_grad).sum()) + 1e-12))
        row_sum_p = q_proj.sum(1).abs()
        row_sum_mean_p = s(row_sum_p.mean())
        row_sum_max_p = s(row_sum_p.max())

        print(
            f"scale={scale:>4.0f} | "
            f"l2_rel={l2_rel:.4e} -> proj={l2_rel_p:.4e} | "
            f"rowsum_mean={row_sum_mean:.4e} -> proj={row_sum_mean_p:.4e} | "
            f"rowsum_max={row_sum_max:.4e} -> proj={row_sum_max_p:.4e} | "
            f"nz_rate={nz_rate:.4f}"
        )

    print("=" * 72)
    print("If row-sum bias is non-trivial at low scale, prefer larger surrogate scale")
    print("and keep zero-sum projection enabled.")
    print("=" * 72)


if __name__ == "__main__":
    main()

