from pathlib import Path
import csv
import matplotlib.pyplot as plt
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/baseline_v1/rfdetr/small"
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)

SCENARIOS = [
    "lodo_1_pabrik",
    "lodo_2_kalteng",
    "lodo_3_malaysia",
]

PLOTS = [
    ("train/loss", "Training Loss", "mean"),
    ("val/ema_mAP_50", "Validation EMA mAP@50", "last"),
    ("val/ema_mAP_50_95", "Validation EMA mAP@50-95", "last"),
]

for scenario in SCENARIOS:
    path = BASE / scenario / "metrics.csv"

    with path.open("r", newline="") as file:
        rows = list(csv.DictReader(file))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, (column, title, method) in zip(axes, PLOTS):
        grouped = defaultdict(list)

        for row in rows:
            try:
                epoch = int(float(row["epoch"]))
                value = float(row[column])
                if value == value:
                    grouped[epoch].append(value)
            except (ValueError, TypeError, KeyError):
                continue

        epochs = sorted(grouped)
        values = []

        for epoch in epochs:
            vals = grouped[epoch]
            values.append(sum(vals) / len(vals) if method == "mean" else vals[-1])

        if values:
            ax.plot(epochs, values, marker=".")
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.grid(True, alpha=0.3)
        else:
            ax.set_title(f"{title} (no data)")

    fig.suptitle(f"RF-DETR Small — {scenario}")
    fig.tight_layout()

    output = OUT / f"progress4_rfdetr_small_{scenario}_curves.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] {output}")
