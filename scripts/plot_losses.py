"""Training curves for the report.

    python scripts/plot_losses.py --results results --out report/figures

Produces (if the corresponding history.json exists):
  loss_transformer.pdf   train / validation loss per epoch (base vs improved) + val F1
  loss_qwen_sft.pdf      SFT train loss per step and validation loss
  grpo_reward.pdf        GRPO mean reward / sampled F1 per step and validation F1
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
C = {"base": "#4C72B0", "improved": "#C44E52", "copy_sub": "#55A868", "train": "#4C72B0", "val": "#DD8452", "f1": "#55A868"}

LBL = {"copy_sub": "copy+subst."}


def load(path):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def smooth(y, k=10):
    out, s = [], 0.0
    for i, v in enumerate(y):
        s += v
        if i >= k:
            s -= y[i - k]
        out.append(s / min(i + 1, k))
    return out


def transformer(res, out):
    runs = {k: load(os.path.join(res, f"transformer_{k}", "history.json")) for k in ("base", "improved", "copy_sub")}
    runs = {k: v for k, v in runs.items() if v}
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for k, h in runs.items():
        ep = [e["epoch"] for e in h["epochs"]]
        axes[0].plot(ep, [e["train_loss"] for e in h["epochs"]], "-", color=C[k], label=f"{LBL.get(k,k)} train")
        axes[0].plot(ep, [e["val_loss"] for e in h["epochs"]], "--", color=C[k], label=f"{LBL.get(k,k)} val")
        f1 = [(e["epoch"], e["val_micro_f1"]) for e in h["epochs"] if "val_micro_f1" in e]
        axes[1].plot(*zip(*f1), "o-", ms=3, color=C[k], label=LBL.get(k, k))
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("cross-entropy (train: label-smoothed)")
    axes[0].legend(fontsize=6, frameon=False)
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("validation micro-F1 (greedy)")
    axes[1].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "loss_transformer.pdf")); fig.savefig(os.path.join(out, "loss_transformer.png"), dpi=200)
    plt.close(fig)


def qwen_sft(res, out):
    h = load(os.path.join(res, "qwen_sft", "history.json"))
    if not h:
        return
    tr = [(r["step"], r["loss"]) for r in h if "loss" in r and "step" in r]
    ev = [(r["step"], r["eval_loss"]) for r in h if "eval_loss" in r]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    if tr:
        ax.plot([s for s, _ in tr], [l for _, l in tr], color=C["train"], alpha=0.35, lw=0.8)
        ax.plot([s for s, _ in tr], smooth([l for _, l in tr]), color=C["train"], label="train (answer tokens)")
    if ev:
        ax.plot(*zip(*ev), "o--", ms=3, color=C["val"], label="validation")
    ax.set_xlabel("optimizer step"); ax.set_ylabel("cross-entropy"); ax.set_yscale("log")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "loss_qwen_sft.pdf")); fig.savefig(os.path.join(out, "loss_qwen_sft.png"), dpi=200)
    plt.close(fig)


def grpo(res, out):
    h = load(os.path.join(res, "qwen_grpo", "history.json"))
    if not h:
        return
    st = [r for r in h if "reward" in r]
    ev = [(r["step"], r["val_micro_f1"]) for r in h if "val_micro_f1" in r]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    if st:
        ax.plot([r["step"] for r in st], smooth([r["reward"] for r in st], 20), color=C["train"], label="mean reward (smoothed)")
        ax.plot([r["step"] for r in st], smooth([r["f1"] for r in st], 20), color=C["f1"], label="sampled F1 (smoothed)")
    if ev:
        ax.plot(*zip(*ev), "o--", ms=3, color=C["val"], label="val micro-F1 (greedy)")
    ax.set_xlabel("GRPO step"); ax.legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "grpo_reward.pdf")); fig.savefig(os.path.join(out, "grpo_reward.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="report/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    transformer(a.results, a.out)
    qwen_sft(a.results, a.out)
    grpo(a.results, a.out)
    print("figures written to", a.out)
