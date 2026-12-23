from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image

from scripts.demo.inference import (
    ENGINE,
    MODEL_LABELS,
    CONFIDENCE_THRESHOLD,
    FOLD_LABELS,
)

IOU_THRESHOLD = 0.50
CLASS_NAMES = ["Unripe", "Ripe"]


def read_ground_truth(label_path, width, height):
    if not label_path.is_file():
        raise FileNotFoundError(f"Label tidak ditemukan: {label_path}")

    ground_truth = []

    for line_no, line in enumerate(
        label_path.read_text().splitlines(), start=1
    ):
        if not line.strip():
            continue

        parts = line.split()
        if len(parts) < 5:
            raise ValueError(f"Format label invalid pada baris {line_no}")

        class_id = int(float(parts[0]))
        if class_id not in (0, 1):
            raise ValueError(f"Class ID tidak valid: {class_id}")

        cx, cy, bw, bh = map(float, parts[1:5])

        x1 = (cx - bw / 2) * width
        y1 = (cy - bh / 2) * height
        x2 = (cx + bw / 2) * width
        y2 = (cy + bh / 2) * height

        ground_truth.append({
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "bbox_xyxy": [x1, y1, x2, y2],
        })

    return ground_truth


def calculate_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    intersection = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def class_aware_match(ground_truth, predictions):
    """
    Confidence-descending, greedy, one-to-one matching.
    Only predictions and GT with the same class can be TP.
    """
    matched_gt = set()
    matched_predictions = set()
    matches = []

    for class_id in (0, 1):
        pred_indices = [
            i for i, p in enumerate(predictions)
            if p["class_id"] == class_id
        ]
        pred_indices.sort(
            key=lambda i: predictions[i]["confidence"],
            reverse=True,
        )

        for pred_idx in pred_indices:
            pred = predictions[pred_idx]
            best_gt = None
            best_iou = 0.0

            for gt_idx, gt in enumerate(ground_truth):
                if gt_idx in matched_gt or gt["class_id"] != class_id:
                    continue

                iou = calculate_iou(
                    pred["bbox_xyxy"], gt["bbox_xyxy"]
                )

                if iou > best_iou:
                    best_iou = iou
                    best_gt = gt_idx

            if best_gt is not None and best_iou >= IOU_THRESHOLD:
                matched_gt.add(best_gt)
                matched_predictions.add(pred_idx)
                matches.append({
                    "prediction_index": pred_idx,
                    "gt_index": best_gt,
                    "iou": best_iou,
                    "type": "TP",
                })

    return matched_gt, matched_predictions, matches


def find_class_mismatches(
    ground_truth,
    predictions,
    matched_gt,
    matched_predictions,
):
    """
    Diagnostic only: pair remaining predictions with overlapping GT
    of a different class. These pairs are NOT counted as TP.
    """
    remaining_predictions = [
        i for i in range(len(predictions))
        if i not in matched_predictions
    ]
    remaining_predictions.sort(
        key=lambda i: predictions[i]["confidence"],
        reverse=True,
    )

    remaining_gt = {
        i for i in range(len(ground_truth))
        if i not in matched_gt
    }

    mismatches = []

    for pred_idx in remaining_predictions:
        pred = predictions[pred_idx]
        best_gt = None
        best_iou = 0.0

        for gt_idx in remaining_gt:
            gt = ground_truth[gt_idx]

            if gt["class_id"] == pred["class_id"]:
                continue

            iou = calculate_iou(
                pred["bbox_xyxy"], gt["bbox_xyxy"]
            )

            if iou > best_iou:
                best_iou = iou
                best_gt = gt_idx

        if best_gt is not None and best_iou >= IOU_THRESHOLD:
            mismatches.append({
                "prediction_index": pred_idx,
                "gt_index": best_gt,
                "iou": best_iou,
            })
            remaining_gt.remove(best_gt)

    return mismatches


def metrics_for_class(class_id, ground_truth, predictions, matches):
    gt_count = sum(g["class_id"] == class_id for g in ground_truth)
    pred_count = sum(p["class_id"] == class_id for p in predictions)

    tp = sum(
        ground_truth[m["gt_index"]]["class_id"] == class_id
        for m in matches
    )

    fp = pred_count - tp
    fn = gt_count - tp

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if recall is not None and precision + recall > 0
        else (0.0 if recall is not None else None)
    )

    return {
        "gt": gt_count,
        "predictions": pred_count,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--label", default=None, help="Explicit Ground Truth label path")
    parser.add_argument("--fold", default="lodo_1_pabrik")
    parser.add_argument("--output", default="reports/progress7")
    args = parser.parse_args()

    image_path = Path(args.image).resolve()
    fold = args.fold

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    label_path = (
        Path(args.label).expanduser().resolve()
        if args.label
        else (
            ROOT / "datasets/experiments/v2" / fold
            / "test/labels" / f"{image_path.stem}.txt"
        )
    )

    with Image.open(image_path) as im:
        width, height = im.size

    ground_truth = read_ground_truth(label_path, width, height)

    print("=" * 75)
    print("SINGLE IMAGE FOUR-MODEL COMPARISON")
    print("=" * 75)
    print("Image:", image_path.name)
    print("Fold:", fold)
    print("Dimensions:", f"{width} x {height}")
    print("Ground truth:", len(ground_truth))
    for class_id, class_name in enumerate(CLASS_NAMES):
        count = sum(g["class_id"] == class_id for g in ground_truth)
        print(f"  {class_name}: {count}")

    output_dir = ROOT / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    detection_rows = []

    try:
        for model_name, model_label in MODEL_LABELS.items():
            print(f"\n{'=' * 65}")
            print("MODEL:", model_label)

            result = ENGINE.predict(
                image_path=image_path,
                model_name=model_name,
                fold=fold,
            )

            predictions = result["predictions"]

            matched_gt, matched_predictions, matches = (
                class_aware_match(ground_truth, predictions)
            )

            mismatches = find_class_mismatches(
                ground_truth,
                predictions,
                matched_gt,
                matched_predictions,
            )

            tp = len(matches)
            fp = len(predictions) - tp
            fn = len(ground_truth) - tp

            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall else 0.0
            )

            per_class = {
                name: metrics_for_class(
                    class_id, ground_truth, predictions, matches
                )
                for class_id, name in enumerate(CLASS_NAMES)
            }

            status_by_prediction = {}
            iou_by_prediction = {}

            for match in matches:
                idx = match["prediction_index"]
                status_by_prediction[idx] = "TP"
                iou_by_prediction[idx] = match["iou"]

            for mismatch in mismatches:
                idx = mismatch["prediction_index"]
                status_by_prediction[idx] = "CLASS_MISMATCH"
                iou_by_prediction[idx] = mismatch["iou"]

            for i, prediction in enumerate(predictions):
                status = status_by_prediction.get(i, "FP")

                detection_rows.append({
                    "model": model_name,
                    "model_label": model_label,
                    "image": image_path.name,
                    "fold": fold,
                    "prediction_no": i + 1,
                    "class": prediction["class_name"],
                    "confidence": prediction["confidence"],
                    "x1": prediction["bbox_xyxy"][0],
                    "y1": prediction["bbox_xyxy"][1],
                    "x2": prediction["bbox_xyxy"][2],
                    "y2": prediction["bbox_xyxy"][3],
                    "status": status,
                    "matched_iou": iou_by_prediction.get(i),
                })

            row = {
                "model": model_name,
                "model_label": model_label,
                "fold": fold,
                "image": image_path.name,
                "gt_count": len(ground_truth),
                "prediction_count": len(predictions),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "class_mismatch_pairs": len(mismatches),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "inference_ms_single_run": result["latency_ms"],
                "unripe_gt": per_class["Unripe"]["gt"],
                "unripe_tp": per_class["Unripe"]["tp"],
                "unripe_fp": per_class["Unripe"]["fp"],
                "unripe_fn": per_class["Unripe"]["fn"],
                "ripe_gt": per_class["Ripe"]["gt"],
                "ripe_tp": per_class["Ripe"]["tp"],
                "ripe_fp": per_class["Ripe"]["fp"],
                "ripe_fn": per_class["Ripe"]["fn"],
            }
            summary_rows.append(row)

            print(
                f"Predictions={len(predictions)} | "
                f"TP={tp} FP={fp} FN={fn} | "
                f"Precision={precision:.4f} "
                f"Recall={recall:.4f} F1={f1:.4f}"
            )
            print("Class mismatches (diagnostic):", len(mismatches))
            print(f"Single-call latency: {result['latency_ms']:.2f} ms")

            for class_name, metrics in per_class.items():
                print(
                    f"  {class_name}: GT={metrics['gt']} "
                    f"Pred={metrics['predictions']} "
                    f"TP={metrics['tp']} FP={metrics['fp']} "
                    f"FN={metrics['fn']}"
                )

            for i, prediction in enumerate(predictions):
                print(
                    f"  Detection {i + 1}: {prediction['class_name']} "
                    f"conf={prediction['confidence']:.4f} "
                    f"status={status_by_prediction.get(i, 'FP')} "
                    f"IoU={iou_by_prediction.get(i, '-')}"
                )

    finally:
        ENGINE.unload()

    summary_path = output_dir / "single_image_comparison.csv"
    detections_path = output_dir / "single_image_detections.csv"

    if summary_rows:
        with summary_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)

    if detection_rows:
        with detections_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(detection_rows[0]))
            writer.writeheader()
            writer.writerows(detection_rows)

    print("\n" + "=" * 75)
    print("COMPARISON COMPLETED")
    print("Summary:", summary_path)
    print("Detections:", detections_path)
    print("=" * 75)


if __name__ == "__main__":
    main()
