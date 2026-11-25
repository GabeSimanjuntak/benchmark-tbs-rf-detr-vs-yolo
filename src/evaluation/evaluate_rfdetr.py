
import argparse
import csv
from pathlib import Path

from rfdetr import RFDETR, ClassThresholds

from src.evaluation.coco_evaluator import (
    build_coco_ground_truth,
    detections_to_coco_results,
    evaluate_coco,
)


def evaluate_rfdetr(checkpoint, scenario, confidence=0.001):
    dataset_dir = Path("datasets/experiments/v2") / scenario

    image_dir = dataset_dir / "test" / "images"
    label_dir = dataset_dir / "test" / "labels"

    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    coco_gt, image_paths = build_coco_ground_truth(
        image_dir,
        label_dir,
    )

    model = RFDETR.from_checkpoint(checkpoint, device="cuda")

    # Keep only the two target classes.
    # All other class IDs, including the no-object slot, are excluded.
    thresholds = ClassThresholds(
        {
            "Unripe": confidence,
            "Ripe": confidence,
        },
        default=float("inf"),
    )

    predictions = []

    print(f"\nEvaluating {checkpoint}")
    print(f"Scenario: {scenario}")
    print(f"Test images: {len(image_paths)}")
    print(f"Model classes: {model.class_names}")

    for image_id, image_path in enumerate(image_paths, start=1):
        detections = model.predict(
            str(image_path),
            threshold=thresholds,
            include_source_image=False,
            antialias=False,
        )

        predictions.extend(
            detections_to_coco_results(image_id, detections)
        )

    print(f"Total predictions: {len(predictions)}")

    return evaluate_coco(coco_gt, predictions)


def save_results(metrics, model_name, scenario):
    output_dir = Path("results/evaluation/diagnostic")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{model_name}_{scenario}.csv"

    rows = [
        {
            "model": model_name,
            "scenario": scenario,
            "class": "all",
            "map50": metrics["map50"],
            "map50_95": metrics["map50_95"],
            "tp": metrics["tp"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "confidence_threshold": metrics["confidence_threshold"],
            "iou_threshold": metrics["iou_threshold"],
        }
    ]

    for item in metrics["per_class_fixed"]:
        rows.append({
            "model": model_name,
            "scenario": scenario,
            "class": item["class"],
            "map50": "",
            "map50_95": "",
            "tp": item["tp"],
            "fp": item["fp"],
            "fn": item["fn"],
            "precision": item["precision"],
            "recall": item["recall"],
            "f1": item["f1"],
            "confidence_threshold": metrics["confidence_threshold"],
            "iou_threshold": metrics["iou_threshold"],
        })

    with output_file.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Results saved: {output_file}")

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument(
        "--scenario",
        required=True,
        choices=[
            "lodo_1_pabrik",
            "lodo_2_kalteng",
            "lodo_3_malaysia",
        ],
    )
    parser.add_argument("--conf", type=float, default=0.001)

    args = parser.parse_args()

    metrics = evaluate_rfdetr(
        checkpoint=args.checkpoint,
        scenario=args.scenario,
        confidence=args.conf,
    )

    print("\n=== RF-DETR EVALUATION RESULTS ===")
    for key in [
        "map50",
        "map50_95",
        "precision",
        "recall",
        "f1",
    ]:
        print(f"{key}: {metrics[key]}")

    save_results(metrics, args.model_name, args.scenario)


if __name__ == "__main__":
    main()
