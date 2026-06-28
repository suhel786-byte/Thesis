"""Generate thesis figures from Main2.ipynb experiment results."""

import os
import numpy as np
import matplotlib.pyplot as plt

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "Images")
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 600,
})


def plot_confusion_matrix(cm, title, filename):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="viridis")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["0", "1"])
    ax.set_yticklabels(["0", "1"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white", fontsize=14, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(os.path.join(OUTPUT_DIR, filename), bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrices():
    matrices = {
        "CM1.png": (16, [[1529, 3], [8, 429]]),
        "CM2.png": (32, [[1539, 3], [2, 425]]),
        "CM3.png": (64, [[1533, 5], [0, 431]]),
        "CM4.png": (128, [[1528, 3], [7, 431]]),
    }
    for filename, (batch, cm) in matrices.items():
        plot_confusion_matrix(np.array(cm), f"Confusion Matrix (Batch Size {batch})", filename)


def save_batch_size_metrics():
    batches = [16, 32, 64, 128]
    accuracy = [99.44, 99.75, 99.75, 99.49]
    precision = [99.30, 99.31, 98.87, 99.31]
    recall = [98.17, 99.54, 100.00, 98.39]
    f1 = [98.73, 99.43, 99.43, 98.85]
    auc = [0.9997, 0.9999, 0.9999, 0.9997]

    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(batches))
    width = 0.18
    metrics = [accuracy, precision, recall, f1]
    labels = ["Accuracy", "Precision", "Recall", "F1-score"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for idx, (values, label, color) in enumerate(zip(metrics, labels, colors)):
        offset = (idx - 1.5) * width
        bars = ax1.bar(x + offset, values, width, label=label, color=color, alpha=0.9)
        for bar in bars:
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.05,
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax2 = ax1.twinx()
    ax2.plot(x, auc, color="#9467bd", marker="o", linewidth=2.2, markersize=7, label="AUC")
    for xi, yi in zip(x, auc):
        ax2.text(xi, yi + 0.00005, f"{yi:.4f}", ha="center", va="bottom", fontsize=8, color="#9467bd")

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(b) for b in batches])
    ax1.set_xlabel("Training Batch Size")
    ax1.set_ylabel("Classification Score (%)")
    ax2.set_ylabel("AUC")
    ax2.set_ylim(0.9990, 1.00005)
    ax1.set_ylim(97.5, 100.5)
    ax1.set_title("CNN-XGBoost Performance Across Batch Sizes")
    ax1.grid(axis="y", linestyle="--", alpha=0.25)
    ax1.spines["top"].set_visible(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower center", ncol=5, fontsize=9)

    fig.savefig(os.path.join(OUTPUT_DIR, "batch_size_metrics.png"), bbox_inches="tight")
    plt.close(fig)


def save_baseline_comparison():
    models = ["LogReg", "RF", "SVM", "XGB", "LSTM", "CNN", "GNN", "Proposed"]
    accuracy = [91.20, 94.80, 92.50, 96.30, 95.60, 97.10, 97.80, 99.75]
    recall = [83.50, 89.30, 85.20, 91.80, 90.40, 93.60, 94.20, 99.54]

    x = np.arange(len(models))
    width = 0.35
    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars1 = ax.bar(x - width / 2, accuracy, width, label="Accuracy (%)", color="#4C72B0")
    bars2 = ax.bar(x + width / 2, recall, width, label="Recall (%)", color="#55A868")

    for bars in (bars1, bars2):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(80, 102)
    ax.set_title("Baseline Comparison vs. Proposed CNN-XGBoost")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(os.path.join(OUTPUT_DIR, "baseline_comparison.png"), bbox_inches="tight")
    plt.close(fig)


def save_performance_gain():
    models = ["LogReg", "RF", "SVM", "XGB", "LSTM", "CNN", "GNN"]
    accuracy_gain = [8.55, 4.95, 7.25, 3.45, 4.15, 2.65, 1.95]
    precision_gain = [10.91, 7.21, 9.61, 4.81, 6.11, 4.01, 3.21]
    recall_gain = [16.04, 10.24, 14.34, 7.74, 9.14, 5.94, 5.34]
    f1_gain = [13.55, 8.75, 12.04, 6.30, 7.65, 4.99, 4.29]

    x = np.arange(len(models))
    width = 0.2
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.set_axisbelow(True)

    bar_groups = [
        ax.bar(x - 1.5 * width, accuracy_gain, width, label="Accuracy Gain", color="#1f77b4"),
        ax.bar(x - 0.5 * width, precision_gain, width, label="Precision Gain", color="#ff7f0e"),
        ax.bar(x + 0.5 * width, recall_gain, width, label="Recall Gain", color="#2ca02c"),
        ax.bar(x + 1.5 * width, f1_gain, width, label="F1 Gain", color="#d62728"),
    ]

    for bar_group in bar_groups:
        for bar in bar_group:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.15,
                f"{height:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylabel("Performance Gain (%)", fontsize=13)
    ax.set_title("Performance Improvement of Proposed CNN-XGBoost over Baseline Models", fontsize=16, pad=15)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=11, frameon=True)

    fig.savefig(os.path.join(OUTPUT_DIR, "figure3_clean_ieee.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    save_confusion_matrices()
    save_batch_size_metrics()
    save_baseline_comparison()
    save_performance_gain()
    print(f"Figures saved to {OUTPUT_DIR}")
