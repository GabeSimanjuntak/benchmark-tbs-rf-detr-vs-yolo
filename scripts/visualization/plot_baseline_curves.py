import csv
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "baseline_v1"
OUT = ROOT / "results" / "visualization" / "baseline"

SCENARIOS = {
    "lodo_1_pabrik": "LODO 1 - Pabrik",
    "lodo_2_kalteng": "LODO 2 - Kalteng",
    "lodo_3_malaysia": "LODO 3 - Malaysia",
}

MODELS = {
    "yolov8n": "YOLOv8n",
    "yolo11n": "YOLO11n",
}

LOSS_METRICS = [
    ("train/box_loss", "Training Box Loss"),
    ("train/cls_loss", "Training Classification Loss"),
    ("train/dfl_loss", "Training DFL Loss"),
    ("val/box_loss", "Validation Box Loss"),
    ("val/cls_loss", "Validation Classification Loss"),
    ("val/dfl_loss", "Validation DFL Loss"),
]

EVAL_METRICS = [
    ("metrics/precision(B)", "Precision"),
    ("metrics/recall(B)", "Recall"),
    ("metrics/mAP50(B)", "mAP@0.5"),
    ("metrics/mAP50-95(B)", "mAP@0.5:0.95"),
]


def load_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def plot_group(scenario, title, metrics, filename):
    fig, axes = plt.subplots(
        2, 3, figsize=(17, 9), constrained_layout=True
    )
    axes = axes.flatten()

    for ax, (column, label) in zip(axes, metrics):
        for model, model_label in MODELS.items():
            path = RUNS / model / scenario / "results.csv"
            rows = load_csv(path)

            epochs = [int(row["epoch"]) for row in rows]
            values = [float(row[column]) for row in rows]

            ax.plot(epochs, values, label=model_label, linewidth=1.8)

        ax.set_title(label)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss" if "loss" in column else "Score")
        ax.grid(True, alpha=0.3)
        ax.legend()

    # Hide unused panels
    for ax in axes[len(metrics):]:
        ax.set_visible(False)

    fig.suptitle(f"{title} | {SCENARIOS[scenario]}", fontsize=15)
    fig.savefig(OUT / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUT / filename}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    for scenario in SCENARIOS:
        for model in MODELS:
            path = RUNS / model / scenario / "results.csv"
            if not path.exists():
                raise FileNotFoundError(path)

            rows = load_csv(path)
            print(f"{model}/{scenario}: {len(rows)} epochs")

            if len(rows) != 100:
                print(f"WARNING: Expected 100 epochs, found {len(rows)}")

        plot_group(
            scenario,
            "Training and Validation Loss",
            LOSS_METRICS,
            f"{scenario}_loss.png",
        )

        plot_group(
            scenario,
            "Evaluation Metrics",
            EVAL_METRICS,
            f"{scenario}_metrics.png",
        )

    print("\nAll baseline plots generated successfully.")


if __name__ == "__main__":
    main()
