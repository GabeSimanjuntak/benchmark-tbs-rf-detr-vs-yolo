
import csv
import math
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("runs/baseline_v1/rfdetr")
OUTPUT = Path("results/visualization/baseline")

MODELS = ["nano", "small", "medium"]

SCENARIOS = [
    "lodo_1_pabrik",
    "lodo_2_kalteng",
    "lodo_3_malaysia",
]

TOTAL_EPOCHS = 100

LOSS_METRICS = [
    ("train/loss", "Total Training Loss"),
    ("train/loss_bbox", "Bounding Box Loss"),
    ("train/loss_ce", "Classification Loss"),
    ("train/loss_giou", "GIoU Loss"),
]

VAL_METRICS = [
    ("val/precision", "Precision"),
    ("val/recall", "Recall"),
    ("val/F1", "F1 Score"),
    ("val/mAP_50", "mAP50"),
    ("val/mAP_50_95", "mAP50-95"),
]


# ============================================================
# LOAD AND PROCESS METRICS
# ============================================================

def load_metrics(model, scenario):
    path = ROOT / model / scenario / "metrics.csv"

    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")

    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    # --------------------------------------------------------
    # TRAINING LOSS
    # --------------------------------------------------------

    # Kelompokkan record training berdasarkan epoch.
    train_grouped = defaultdict(list)

    for row in rows:
        epoch = int(row["epoch"])

        if row["train/loss"] not in ("", None):
            train_grouped[epoch].append(row)

    train_by_epoch = {}

    # Jika terdapat beberapa record pada epoch yang sama,
    # gunakan rata-rata nilai loss.
    for epoch, records in train_grouped.items():
        train_by_epoch[epoch] = {}

        for metric, _ in LOSS_METRICS:
            values = [
                float(row[metric])
                for row in records
                if row[metric] not in ("", None)
            ]

            if values:
                train_by_epoch[epoch][metric] = (
                    sum(values) / len(values)
                )
            else:
                train_by_epoch[epoch][metric] = None

    # --------------------------------------------------------
    # VALIDATION METRICS
    # --------------------------------------------------------

    # Ambil validation record terakhir pada setiap epoch.
    val_by_epoch = {}

    for row in rows:
        epoch = int(row["epoch"])

        if row["val/mAP_50"] not in ("", None):
            val_by_epoch[epoch] = row

    return train_by_epoch, val_by_epoch


# ============================================================
# PLOT TRAINING LOSS
# ============================================================

def plot_loss(scenario):
    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 10)
    )

    axes = axes.flatten()

    for model in MODELS:
        train, _ = load_metrics(model, scenario)

        epochs = list(range(TOTAL_EPOCHS))

        for ax, (metric, label) in zip(axes, LOSS_METRICS):

            # Epoch tanpa record loss menjadi NaN,
            # sehingga grafik menampilkan celah.
            values = [
                train[e][metric]
                if e in train and train[e][metric] is not None
                else float("nan")
                for e in epochs
            ]

            ax.plot(
                epochs,
                values,
                label=model.upper(),
                linewidth=1.8
            )

    for ax, (_, label) in zip(axes, LOSS_METRICS):
        ax.set_title(label)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_xlim(0, TOTAL_EPOCHS - 1)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle(
        f"RF-DETR Training Loss - {scenario}",
        fontsize=15
    )

    fig.tight_layout()

    OUTPUT.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT / f"rfdetr_{scenario}_loss.png"

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"[SUCCESS] Loss plot: {output_path}")


# ============================================================
# PLOT VALIDATION METRICS
# ============================================================

def plot_validation(scenario):
    fig, axes = plt.subplots(
        2, 3,
        figsize=(17, 10)
    )

    axes = axes.flatten()

    for model in MODELS:
        _, validation = load_metrics(model, scenario)

        for ax, (metric, label) in zip(axes, VAL_METRICS):

            epochs = sorted(
                epoch
                for epoch, row in validation.items()
                if row[metric] not in ("", None)
            )

            values = [
                float(validation[epoch][metric])
                for epoch in epochs
            ]

            ax.plot(
                epochs,
                values,
                label=model.upper(),
                linewidth=1.8
            )

    for ax, (_, label) in zip(axes, VAL_METRICS):
        ax.set_title(label)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Score")
        ax.set_xlim(0, TOTAL_EPOCHS - 1)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()

    # Panel keenam tidak digunakan.
    axes[-1].axis("off")

    fig.suptitle(
        f"RF-DETR Validation Metrics - {scenario}",
        fontsize=15
    )

    fig.tight_layout()

    OUTPUT.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT / f"rfdetr_{scenario}_metrics.png"

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"[SUCCESS] Validation plot: {output_path}")


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_data():
    print("\n" + "=" * 65)
    print("RF-DETR BASELINE DATA VALIDATION")
    print("=" * 65)

    for model in MODELS:
        for scenario in SCENARIOS:
            train, validation = load_metrics(model, scenario)

            train_records = sum(
                1 for e in train
                if train[e]["train/loss"] is not None
            )

            val_records = len(validation)

            missing_epochs = sorted(
                set(range(TOTAL_EPOCHS)) - set(train.keys())
            )

            print(
                f"{model.upper():7} | {scenario:16} | "
                f"train={train_records:3} | "
                f"validation={val_records:3} | "
                f"missing={missing_epochs or '-'}"
            )


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 65)
    print("RF-DETR BASELINE VISUALIZATION")
    print("=" * 65)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    # Periksa ketersediaan data.
    validate_data()

    # Buat grafik untuk ketiga skenario.
    for scenario in SCENARIOS:
        print(f"\nProcessing: {scenario}")

        plot_loss(scenario)
        plot_validation(scenario)

    print("\n" + "=" * 65)
    print("ALL RF-DETR BASELINE PLOTS GENERATED")
    print("=" * 65)

    print(f"Output directory: {OUTPUT.resolve()}")
    print("Total generated plots: 6")


if __name__ == "__main__":
    main()
