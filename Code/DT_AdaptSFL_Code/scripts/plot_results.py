from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="outputs/training_log.csv")
    parser.add_argument("--output", default="outputs/accuracy_time.pdf")
    parser.add_argument("--task", default="cifar10_noniid_vgg16")
    args = parser.parse_args()
    data = pd.read_csv(args.log)
    data = data[data["task"] == args.task]
    if data.empty:
        raise RuntimeError(f"No rows for task: {args.task}")
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for method, group in data.groupby("method"):
        stats = group.groupby("simulated_time_s")["test_accuracy_pct"].agg(["mean", "std"]).reset_index()
        ax.plot(stats["simulated_time_s"], stats["mean"], label=method)
        ax.fill_between(
            stats["simulated_time_s"],
            stats["mean"] - stats["std"].fillna(0),
            stats["mean"] + stats["std"].fillna(0),
            alpha=0.15,
        )
    ax.set_xlabel("End-to-end Training Time (s)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    main()
