"""
visualize_results.py - Create charts and graphs from the research results
This script reads the comparison_results.json file and creates visual charts
showing the difference between LoRA and QLoRA.
Run AFTER train_compare.py has finished.
Run with: python3 visualize_results.py
"""

# json for reading the results file
import json

# os for file operations
import os

# matplotlib is the main Python library for creating charts and graphs
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# numpy for calculations
import numpy as np

# ── SETTINGS ──────────────────────────────────────────────────────────────────
RESULTS_FILE = "./results/comparison_results.json"
CHARTS_DIR   = "./results/charts"
os.makedirs(CHARTS_DIR, exist_ok=True)


def load_results() -> dict:
    """Load the comparison results from the JSON file."""
    if not os.path.exists(RESULTS_FILE):
        print(f"Results file not found at {RESULTS_FILE}")
        print("Please run train_compare.py first.")
        return None

    with open(RESULTS_FILE, "r") as f:
        return json.load(f)


def plot_memory_comparison(lora: dict, qlora: dict):
    """
    Create a bar chart comparing GPU memory usage between LoRA and QLoRA.
    This is the most important chart - it shows the key finding of the research.
    """
    # Data for the chart
    categories = ["Base Model\nMemory (MB)", "With LoRA/QLoRA\nMemory (MB)", "Peak Training\nMemory (MB)"]
    lora_values  = [lora["memory_base_model_mb"],  lora["memory_with_lora_mb"],  lora["memory_peak_training_mb"]]
    qlora_values = [qlora["memory_base_model_mb"], qlora["memory_with_lora_mb"], qlora["memory_peak_training_mb"]]

    # Set up the chart
    fig, ax = plt.subplots(figsize=(10, 6))

    # Position of bars on x-axis
    x = np.arange(len(categories))
    width = 0.35  # width of each bar

    # Draw the bars
    bars_lora  = ax.bar(x - width/2, lora_values,  width, label="LoRA",  color="#2196F3", alpha=0.8)
    bars_qlora = ax.bar(x + width/2, qlora_values, width, label="QLoRA", color="#4CAF50", alpha=0.8)

    # Add value labels on top of each bar
    for bar in bars_lora:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                f"{bar.get_height():.0f}MB", ha="center", va="bottom", fontsize=9)
    for bar in bars_qlora:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                f"{bar.get_height():.0f}MB", ha="center", va="bottom", fontsize=9)

    # Labels and title
    ax.set_xlabel("Memory Metric", fontsize=12)
    ax.set_ylabel("GPU Memory (MB)", fontsize=12)
    ax.set_title("GPU Memory Usage: LoRA vs QLoRA\n(Lower is better)", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    # Save the chart
    path = os.path.join(CHARTS_DIR, "memory_comparison.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_training_time(lora: dict, qlora: dict):
    """
    Create a bar chart comparing training time between LoRA and QLoRA.
    """
    methods = ["LoRA", "QLoRA"]
    times   = [lora["training_time_minutes"], qlora["training_time_minutes"]]
    colors  = ["#2196F3", "#4CAF50"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(methods, times, color=colors, alpha=0.8, width=0.4)

    # Add value labels on bars
    for bar, time_val in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f"{time_val:.1f} min", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylabel("Training Time (minutes)", fontsize=12)
    ax.set_title("Training Time: LoRA vs QLoRA\n(Lower is better)", fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    path = os.path.join(CHARTS_DIR, "training_time.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_quality_comparison(lora: dict, qlora: dict):
    """
    Create a bar chart comparing final training loss between LoRA and QLoRA.
    Lower loss = better quality output from the model.
    This chart shows that QLoRA achieves similar quality despite using less memory.
    """
    methods = ["LoRA", "QLoRA"]
    losses  = [lora["final_train_loss"], qlora["final_train_loss"]]
    colors  = ["#2196F3", "#4CAF50"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(methods, losses, color=colors, alpha=0.8, width=0.4)

    for bar, loss in zip(bars, losses):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f"{loss:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylabel("Final Training Loss", fontsize=12)
    ax.set_title("Training Loss: LoRA vs QLoRA\n(Lower is better — similar values = similar quality)", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    path = os.path.join(CHARTS_DIR, "quality_comparison.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_summary_dashboard(lora: dict, qlora: dict, summary: dict):
    """
    Create a single summary dashboard showing all key metrics together.
    This is the chart you would show in a presentation or research paper.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("LoRA vs QLoRA: Research Summary", fontsize=16, fontweight="bold", y=1.02)

    colors = ["#2196F3", "#4CAF50"]

    # Chart 1: Memory
    axes[0].bar(["LoRA", "QLoRA"],
                [lora["memory_peak_training_mb"], qlora["memory_peak_training_mb"]],
                color=colors, alpha=0.8)
    axes[0].set_title("Peak GPU Memory (MB)\nLower is better", fontsize=11)
    axes[0].set_ylabel("MB")
    for i, v in enumerate([lora["memory_peak_training_mb"], qlora["memory_peak_training_mb"]]):
        axes[0].text(i, v + 5, f"{v:.0f}", ha="center", fontweight="bold")

    # Chart 2: Training Time
    axes[1].bar(["LoRA", "QLoRA"],
                [lora["training_time_minutes"], qlora["training_time_minutes"]],
                color=colors, alpha=0.8)
    axes[1].set_title("Training Time (minutes)\nLower is better", fontsize=11)
    axes[1].set_ylabel("Minutes")
    for i, v in enumerate([lora["training_time_minutes"], qlora["training_time_minutes"]]):
        axes[1].text(i, v + 0.05, f"{v:.1f}", ha="center", fontweight="bold")

    # Chart 3: Quality (loss)
    axes[2].bar(["LoRA", "QLoRA"],
                [lora["final_train_loss"], qlora["final_train_loss"]],
                color=colors, alpha=0.8)
    axes[2].set_title("Final Training Loss\nLower is better (similar = good)", fontsize=11)
    axes[2].set_ylabel("Loss")
    for i, v in enumerate([lora["final_train_loss"], qlora["final_train_loss"]]):
        axes[2].text(i, v + 0.001, f"{v:.4f}", ha="center", fontweight="bold")

    # Add legend
    lora_patch  = mpatches.Patch(color="#2196F3", label="LoRA")
    qlora_patch = mpatches.Patch(color="#4CAF50", label="QLoRA")
    fig.legend(handles=[lora_patch, qlora_patch], loc="lower center", ncol=2, fontsize=11)

    # Add conclusion text at the bottom
    conclusion = summary.get("conclusion", "")
    fig.text(0.5, -0.05, f"Key Finding: {conclusion}",
             ha="center", fontsize=10, style="italic", color="#555")

    path = os.path.join(CHARTS_DIR, "summary_dashboard.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def main():
    print("Generating research charts...")

    # Load results
    data = load_results()
    if data is None:
        return

    lora    = data["lora"]
    qlora   = data["qlora"]
    summary = data["summary"]

    # Generate all charts
    plot_memory_comparison(lora, qlora)
    plot_training_time(lora, qlora)
    plot_quality_comparison(lora, qlora)
    plot_summary_dashboard(lora, qlora, summary)

    print(f"\nAll charts saved to {CHARTS_DIR}/")
    print("\nKey Finding:")
    print(summary["conclusion"])


if __name__ == "__main__":
    main()
