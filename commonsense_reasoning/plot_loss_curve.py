#!/usr/bin/env python3
"""
Plot train/eval loss from loss_metrics.csv on a single axis.

Features:
- One axis with both train and eval curves.
- Designed for long runs (e.g. 30k+ steps): large canvas + smoothed train trend.
- Marks the selected final model point (best eval loss) as a bold red dot.

Usage example:
  python plot_loss_curve.py \
    --csv ./finetuned_result/dora_r32_jittor/loss_metrics.csv \
    --out ./finetuned_result/dora_r32_jittor/loss_curve.png
"""

import argparse
import csv
import os
from typing import List, Tuple

import numpy as np


def moving_average(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or y.size < window:
        return y.copy()
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    y_pad = np.pad(y, (pad_left, pad_right), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(y_pad, kernel, mode="valid")


def load_metrics(csv_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_steps: List[int] = []
    train_losses: List[float] = []
    eval_steps: List[int] = []
    eval_losses: List[float] = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"step", "split", "loss"}
        missing = required.difference(set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}")
        for row in reader:
            split = (row.get("split") or "").strip().lower()
            try:
                step = int(float(row["step"]))
                loss = float(row["loss"])
            except Exception:
                continue
            if split == "train":
                train_steps.append(step)
                train_losses.append(loss)
            elif split == "eval":
                eval_steps.append(step)
                eval_losses.append(loss)

    if not train_steps:
        raise ValueError("No train rows found in CSV (split=train).")

    train_steps_np = np.asarray(train_steps, dtype=np.int64)
    train_losses_np = np.asarray(train_losses, dtype=np.float64)
    train_order = np.argsort(train_steps_np)
    train_steps_np = train_steps_np[train_order]
    train_losses_np = train_losses_np[train_order]

    eval_steps_np = np.asarray(eval_steps, dtype=np.int64) if eval_steps else np.asarray([], dtype=np.int64)
    eval_losses_np = np.asarray(eval_losses, dtype=np.float64) if eval_losses else np.asarray([], dtype=np.float64)
    if eval_steps_np.size > 0:
        eval_order = np.argsort(eval_steps_np)
        eval_steps_np = eval_steps_np[eval_order]
        eval_losses_np = eval_losses_np[eval_order]

    return train_steps_np, train_losses_np, eval_steps_np, eval_losses_np


def parse_args():
    p = argparse.ArgumentParser(description="Plot train/eval loss curves from loss_metrics.csv")
    p.add_argument("--csv", required=True, help="Path to loss_metrics.csv")
    p.add_argument(
        "--out",
        default="",
        help="Output image path. Default: <csv_dir>/loss_curve.png",
    )
    p.add_argument("--title", default="Training / Validation Loss")
    p.add_argument(
        "--smooth_window",
        type=int,
        default=31,
        help="Train-loss moving average window (in logged points, not steps).",
    )
    p.add_argument(
        "--y_percentile",
        type=float,
        default=99.5,
        help="Auto y-axis upper bound percentile for better visibility.",
    )
    p.add_argument(
        "--y_max",
        type=float,
        default=0.0,
        help="Manual y-axis max. <=0 means auto.",
    )
    return p.parse_args()


def main():
    args = parse_args()

    csv_path = os.path.abspath(args.csv)
    if not os.path.exists(csv_path):
        raise FileNotFoundError(csv_path)

    if args.out:
        out_path = os.path.abspath(args.out)
    else:
        out_path = os.path.join(os.path.dirname(csv_path), "loss_curve.png")

    train_steps, train_losses, eval_steps, eval_losses = load_metrics(csv_path)
    train_smooth = moving_average(train_losses, max(1, int(args.smooth_window)))

    # Robust y-range for visibility on long runs.
    all_losses = train_losses if eval_losses.size == 0 else np.concatenate([train_losses, eval_losses])
    y_low = max(0.0, float(np.percentile(all_losses, 0.5)) - 0.05)
    if args.y_max > 0:
        y_high = float(args.y_max)
    else:
        y_high = float(np.percentile(all_losses, max(50.0, min(100.0, args.y_percentile))))
        y_high = max(y_high, float(np.max(eval_losses)) if eval_losses.size > 0 else y_high)
        y_high = max(y_high, float(np.max(train_losses)))
        y_high *= 1.08
    if y_high <= y_low:
        y_high = y_low + 1.0

    # Lazy import so script can still be inspected without matplotlib installed.
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    plt.figure(figsize=(16, 7), dpi=150)
    ax = plt.gca()

    # Train raw + smooth
    ax.plot(
        train_steps,
        train_losses,
        color="#4E79A7",
        alpha=0.20,
        linewidth=1.0,
        label="Train loss (raw)",
    )
    ax.plot(
        train_steps,
        train_smooth,
        color="#1F77B4",
        alpha=0.95,
        linewidth=2.2,
        label=f"Train loss (MA, w={max(1, int(args.smooth_window))})",
    )

    # Eval curve
    if eval_steps.size > 0:
        ax.plot(
            eval_steps,
            eval_losses,
            color="#FF7F0E",
            marker="o",
            markersize=4.0,
            linewidth=1.8,
            alpha=0.95,
            label="Eval loss",
        )

        # Final selected model point: best eval loss
        best_idx = int(np.argmin(eval_losses))
        best_step = int(eval_steps[best_idx])
        best_loss = float(eval_losses[best_idx])
        ax.scatter(
            [best_step],
            [best_loss],
            s=180,
            color="red",
            edgecolors="black",
            linewidths=1.2,
            zorder=6,
            label=f"Selected best model (step={best_step}, loss={best_loss:.4f})",
        )
        ax.annotate(
            f"Best @ step {best_step}\nloss={best_loss:.4f}",
            xy=(best_step, best_loss),
            xytext=(18, -18),
            textcoords="offset points",
            fontsize=10,
            color="red",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="red", alpha=0.85),
            arrowprops=dict(arrowstyle="->", color="red", lw=1.2),
        )

    ax.set_title(args.title, fontsize=14, pad=12)
    ax.set_xlabel("Step", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_ylim(y_low, y_high)
    ax.set_xlim(left=0, right=max(1, int(train_steps[-1]) if train_steps.size > 0 else 1))

    ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.grid(True, linestyle="--", alpha=0.28)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.95)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot: {out_path}")
    print(f"Input CSV: {csv_path}")


if __name__ == "__main__":
    main()

