from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from pathlib import Path
from collections import defaultdict
import sys

import numpy as np
from PIL import Image, ImageDraw

# Make the repository root importable when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.coco_evaluator import (
    build_coco_ground_truth,
    evaluate_coco,
    evaluate_fixed_threshold,
)

FOLDS = [
    "lodo_1_pabrik",
    "lodo_2_kalteng",
    "lodo_3_malaysia",
]

CLASS_NAMES = ["Unripe", "Ripe"]
BACKGROUND = 2
CM_NAMES = ["Unripe", "Ripe", "Background"]

MODEL_REGISTRY = {
    "rfdetr_small_baseline": {
        "family": "rfdetr",
        "checkpoint": "runs/baseline_v1/rfdetr/small/{fold}/checkpoint_best_ema.pth",
    },
    "rfdetr_progress5_a1": {
        "family": "rfdetr",
        "checkpoint": (
            "runs/progress5/ablation/"
            "A1_without_horizontal_flip_albu/{fold}/checkpoint_best_ema.pth"
        ),
    },
    "yolo11n": {
        "family": "yolo",
        "checkpoint": "runs/baseline_v1/yolo11n/{fold}/weights/best.pt",
    },
    "yolov8n": {
        "family": "yolo",
        "checkpoint": "runs/baseline_v1/yolov8n/{fold}/weights/best.pt",
    },
}


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(data), f, indent=2, ensure_ascii=False)


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def to_numpy(value):
    if value is None:
        return np.empty((0,), dtype=float)
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def normalize_names(names):
    if names is None:
        return None

    if isinstance(names, dict):
        ordered = []
        for i in range(len(CLASS_NAMES)):
            value = names.get(i, names.get(str(i)))
            if value is None:
                return None
            ordered.append(str(value))
    else:
        ordered = [str(x) for x in names]

    return [x.strip().lower() for x in ordered]


def validate_model_classes(model, family, model_name, fold):
    names = (
        getattr(model, "class_names", None)
        if family == "rfdetr"
        else getattr(model, "names", None)
    )

    normalized = normalize_names(names)

    if normalized is None:
        print(
            f"WARNING: class names tidak dapat dibaca dari {model_name}/{fold}. "
            "Pemetaan checkpoint perlu diperiksa."
        )
        return

    expected = [x.lower() for x in CLASS_NAMES]
    if normalized != expected:
        raise ValueError(
            f"Class order mismatch pada {model_name}/{fold}: "
            f"checkpoint={normalized}, expected={expected}"
        )

    print("Class mapping:", names)


def load_model(model_name, fold, args):
    config = MODEL_REGISTRY[model_name]
    family = config["family"]
    checkpoint = Path(config["checkpoint"].format(fold=fold))

    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {checkpoint}")

    print(f"\nLoading {model_name}")
    print(f"Checkpoint: {checkpoint}")

    if family == "rfdetr":
        from rfdetr import RFDETR, ClassThresholds

        model = RFDETR.from_checkpoint(
            str(checkpoint),
            device=args.device,
        )

        thresholds = ClassThresholds(
            {
                "Unripe": args.pred_conf,
                "Ripe": args.pred_conf,
            },
            default=float("inf"),
        )
    else:
        from ultralytics import YOLO

        model = YOLO(str(checkpoint))
        thresholds = None

    validate_model_classes(model, family, model_name, fold)
    return model, family, checkpoint, thresholds


def extract_predictions(model, family, image_path, image_width, image_height,
                        thresholds, args):
    if family == "rfdetr":
        detections = model.predict(
            str(image_path),
            threshold=thresholds,
            include_source_image=False,
            antialias=False,
        )

        if detections is None or len(detections) == 0:
            return []

        boxes = to_numpy(detections.xyxy).reshape(-1, 4)
        scores = to_numpy(detections.confidence).reshape(-1)
        classes = to_numpy(detections.class_id).reshape(-1)

    else:
        yolo_device = "0" if args.device.startswith("cuda") else "cpu"

        result = model.predict(
            source=str(image_path),
            imgsz=args.yolo_imgsz,
            conf=args.pred_conf,
            iou=args.yolo_nms_iou,
            max_det=args.max_det,
            device=yolo_device,
            verbose=False,
            augment=False,
        )[0]

        if result.boxes is None or len(result.boxes) == 0:
            return []

        boxes = to_numpy(result.boxes.xyxy).reshape(-1, 4)
        scores = to_numpy(result.boxes.conf).reshape(-1)
        classes = to_numpy(result.boxes.cls).reshape(-1)

    predictions = []

    for box, score, class_id in zip(boxes, scores, classes):
        score = float(score)
        class_id = int(class_id)

        if score < args.pred_conf:
            continue

        if class_id not in (0, 1):
            raise ValueError(f"Predicted class ID tidak valid: {class_id}")

        x1, y1, x2, y2 = map(float, box)

        x1 = min(max(x1, 0.0), float(image_width))
        y1 = min(max(y1, 0.0), float(image_height))
        x2 = min(max(x2, 0.0), float(image_width))
        y2 = min(max(y2, 0.0), float(image_height))

        if x2 <= x1 or y2 <= y1:
            continue

        predictions.append({
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "confidence": score,
            "bbox_xyxy": [x1, y1, x2, y2],
        })

    return predictions


def xyxy_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def match_boxes_class_agnostic(ground_truth, predictions, iou_threshold):
    """
    Match in two stages:
    1. Same-class greedy matching, identical to evaluate_fixed_threshold().
    2. Cross-class matching for residual objects to identify class confusion.

    This ensures the confusion-matrix diagonal equals the fixed-threshold
    class-aware TP count.
    """
    matches = []
    matched_gt = set()
    matched_pred = set()

    # Stage 1: Same-class matching, following the existing evaluator.
    for class_id in (0, 1):
        gt_indices = [
            i for i, gt in enumerate(ground_truth)
            if gt["class_id"] == class_id
        ]

        pred_indices = sorted(
            [
                i for i, pred in enumerate(predictions)
                if pred["class_id"] == class_id
            ],
            key=lambda i: predictions[i]["confidence"],
            reverse=True,
        )

        for pi in pred_indices:
            best_iou = 0.0
            best_gi = None

            for gi in gt_indices:
                if gi in matched_gt:
                    continue

                iou = xyxy_iou(
                    predictions[pi]["bbox_xyxy"],
                    ground_truth[gi]["bbox_xyxy"],
                )

                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi

            if best_gi is not None and best_iou >= iou_threshold:
                matches.append((best_gi, pi, best_iou))
                matched_gt.add(best_gi)
                matched_pred.add(pi)

    # Stage 2: Match remaining objects across different classes.
    remaining_gt = [
        i for i in range(len(ground_truth))
        if i not in matched_gt
    ]
    remaining_pred = [
        i for i in range(len(predictions))
        if i not in matched_pred
    ]

    if remaining_gt and remaining_pred:
        candidates = []

        for gi in remaining_gt:
            for pi in remaining_pred:
                if ground_truth[gi]["class_id"] == predictions[pi]["class_id"]:
                    continue

                iou = xyxy_iou(
                    ground_truth[gi]["bbox_xyxy"],
                    predictions[pi]["bbox_xyxy"],
                )

                if iou >= iou_threshold:
                    candidates.append((iou, gi, pi))

        # Prefer the highest-IoU cross-class pairs, one-to-one.
        candidates.sort(reverse=True)

        for iou, gi, pi in candidates:
            if gi in matched_gt or pi in matched_pred:
                continue

            matches.append((gi, pi, iou))
            matched_gt.add(gi)
            matched_pred.add(pi)

    unmatched_gt = set(range(len(ground_truth))) - matched_gt
    unmatched_pred = set(range(len(predictions))) - matched_pred

    return matches, unmatched_gt, unmatched_pred


def build_confusion_and_errors(records, model_name, fold, fixed_conf, iou_threshold):
    # Baris = kelas aktual, kolom = kelas prediksi.
    # Index 2 adalah Background.
    matrix = np.zeros((3, 3), dtype=np.int64)

    error_rows = []
    error_image_counts = defaultdict(int)

    for record in records:
        gt = record["ground_truth"]
        predictions = [
            p for p in record["predictions"]
            if p["confidence"] >= fixed_conf
        ]

        matches, unmatched_gt, unmatched_pred = match_boxes_class_agnostic(
            gt,
            predictions,
            iou_threshold,
        )

        for gi, pi, iou in matches:
            true_class = gt[gi]["class_id"]
            pred_class = predictions[pi]["class_id"]

            matrix[true_class, pred_class] += 1

            if true_class != pred_class:
                error_image_counts[record["image_id"]] += 1
                error_rows.append({
                    "model": model_name,
                    "fold": fold,
                    "image": record["file_name"],
                    "error_type": "class_confusion",
                    "true_class": CLASS_NAMES[true_class],
                    "predicted_class": CLASS_NAMES[pred_class],
                    "iou": iou,
                    "confidence": predictions[pi]["confidence"],
                    "gt_bbox_xyxy": json.dumps(gt[gi]["bbox_xyxy"]),
                    "pred_bbox_xyxy": json.dumps(predictions[pi]["bbox_xyxy"]),
                })

        for gi in unmatched_gt:
            true_class = gt[gi]["class_id"]
            matrix[true_class, BACKGROUND] += 1
            error_image_counts[record["image_id"]] += 1

            error_rows.append({
                "model": model_name,
                "fold": fold,
                "image": record["file_name"],
                "error_type": "false_negative",
                "true_class": CLASS_NAMES[true_class],
                "predicted_class": "Background",
                "iou": "",
                "confidence": "",
                "gt_bbox_xyxy": json.dumps(gt[gi]["bbox_xyxy"]),
                "pred_bbox_xyxy": "",
            })

        for pi in unmatched_pred:
            pred_class = predictions[pi]["class_id"]
            matrix[BACKGROUND, pred_class] += 1
            error_image_counts[record["image_id"]] += 1

            error_rows.append({
                "model": model_name,
                "fold": fold,
                "image": record["file_name"],
                "error_type": "false_positive",
                "true_class": "Background",
                "predicted_class": CLASS_NAMES[pred_class],
                "iou": "",
                "confidence": predictions[pi]["confidence"],
                "gt_bbox_xyxy": "",
                "pred_bbox_xyxy": json.dumps(predictions[pi]["bbox_xyxy"]),
            })

    return matrix, error_rows, error_image_counts


def save_confusion_matrix(output_dir, matrix, model_name, fold):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    write_csv(
        output_dir / "confusion_matrix.csv",
        [
            {"actual_class": CM_NAMES[i], **{
                CM_NAMES[j]: int(matrix[i, j]) for j in range(3)
            }}
            for i in range(3)
        ],
        ["actual_class", *CM_NAMES],
    )

    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix, dtype=float),
        where=row_sums != 0,
    )

    write_csv(
        output_dir / "confusion_matrix_normalized.csv",
        [
            {"actual_class": CM_NAMES[i], **{
                CM_NAMES[j]: float(normalized[i, j]) for j in range(3)
            }}
            for i in range(3)
        ],
        ["actual_class", *CM_NAMES],
    )

    for values, title, filename, fmt in [
        (matrix, "Confusion Matrix (Counts)", "confusion_matrix.png", "d"),
        (normalized, "Confusion Matrix (Row Normalized)",
         "confusion_matrix_normalized.png", ".2f"),
    ]:
        fig, ax = plt.subplots(figsize=(6, 5))
        image = ax.imshow(values, cmap="Blues")
        ax.set_xticks(range(3), CM_NAMES)
        ax.set_yticks(range(3), CM_NAMES)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        ax.set_title(f"{title}\n{model_name} | {fold}")

        for i in range(3):
            for j in range(3):
                ax.text(
                    j, i, format(values[i, j], fmt),
                    ha="center", va="center",
                )

        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=180)
        plt.close(fig)


def save_error_visualizations(output_dir, records, error_image_counts, max_images):
    sample_dir = output_dir / "error_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)

    record_by_id = {r["image_id"]: r for r in records}
    selected = sorted(
        error_image_counts.items(),
        key=lambda item: (-item[1], item[0]),
    )[:max_images]

    for index, (image_id, error_count) in enumerate(selected, start=1):
        record = record_by_id[image_id]

        with Image.open(record["image_path"]) as source:
            image = source.convert("RGB")

        draw = ImageDraw.Draw(image)

        for gt in record["ground_truth"]:
            x1, y1, x2, y2 = gt["bbox_xyxy"]
            draw.rectangle(
                (x1, y1, x2, y2),
                outline="lime",
                width=3,
            )
            draw.text(
                (x1, max(0, y1 - 14)),
                f"GT {gt['class_name']}",
                fill="lime",
            )

        for pred in record["predictions"]:
            x1, y1, x2, y2 = pred["bbox_xyxy"]
            draw.rectangle(
                (x1, y1, x2, y2),
                outline="red",
                width=3,
            )
            draw.text(
                (x1, min(image.height - 12, y2 + 2)),
                f"Pred {pred['class_name']} {pred['confidence']:.2f}",
                fill="red",
            )

        output_name = (
            f"{index:03d}_{Path(record['file_name']).stem}_"
            f"errors{error_count}.jpg"
        )
        image.save(sample_dir / output_name, quality=92)


def build_per_class_rows(metrics, model_name, fold):
    map_items = {
        item["class"]: item
        for item in metrics.get("per_class", [])
    }
    fixed_items = {
        item["class"]: item
        for item in metrics.get("per_class_fixed", [])
    }

    rows = []

    for class_name in [*CLASS_NAMES, "all"]:
        map_item = map_items.get(class_name, {})
        fixed_item = fixed_items.get(class_name, {})

        rows.append({
            "model": model_name,
            "fold": fold,
            "class": class_name,
            "map50": map_item.get("map@50", ""),
            "map50_95": map_item.get("map@50:95", ""),
            "precision_best_f1": map_item.get("precision", ""),
            "recall_best_f1": map_item.get("recall", ""),
            "tp": fixed_item.get("tp", ""),
            "fp": fixed_item.get("fp", ""),
            "fn": fixed_item.get("fn", ""),
            "precision_fixed": fixed_item.get("precision", ""),
            "recall_fixed": fixed_item.get("recall", ""),
            "f1_fixed": fixed_item.get("f1", ""),
        })

    return rows


def aggregate_results(output_root):
    summary_files = sorted(output_root.glob("*/lodo_*/metrics.json"))

    fold_rows = []
    class_rows = []
    error_rows = []

    for summary_file in summary_files:
        data = json.loads(summary_file.read_text(encoding="utf-8"))
        metrics = data["metrics"]

        fold_rows.append({
            "model": data["model"],
            "fold": data["fold"],
            "image_count": data["image_count"],
            "ground_truth_objects": data["ground_truth_objects"],
            "prediction_count": data["prediction_count"],
            "map50": metrics.get("map50"),
            "map75": metrics.get("map75"),
            "map50_95": metrics.get("map50_95"),
            "precision": metrics.get("precision"),
            "recall": metrics.get("recall"),
            "f1": metrics.get("f1"),
            "precision_best_f1": metrics.get("precision_best_f1"),
            "recall_best_f1": metrics.get("recall_best_f1"),
            "tp": metrics.get("tp"),
            "fp": metrics.get("fp"),
            "fn": metrics.get("fn"),
        })

        class_file = summary_file.parent / "per_class_metrics.csv"
        if class_file.exists():
            with class_file.open(encoding="utf-8", newline="") as f:
                class_rows.extend(csv.DictReader(f))

        error_file = summary_file.parent / "error_cases.csv"
        if error_file.exists():
            with error_file.open(encoding="utf-8", newline="") as f:
                error_rows.extend(csv.DictReader(f))

    fold_columns = [
        "model", "fold", "image_count", "ground_truth_objects",
        "prediction_count", "map50", "map75", "map50_95",
        "precision", "recall", "f1",
        "precision_best_f1", "recall_best_f1", "tp", "fp", "fn",
    ]

    write_csv(
        output_root / "per_fold_metrics.csv",
        fold_rows,
        fold_columns,
    )

    metric_keys = [
        "map50", "map75", "map50_95",
        "precision", "recall", "f1",
    ]

    grouped = defaultdict(list)
    for row in fold_rows:
        grouped[row["model"]].append(row)

    macro_rows = []
    for model_name, rows in sorted(grouped.items()):
        summary = {"model": model_name, "fold_count": len(rows)}

        for key in metric_keys:
            values = [
                float(row[key]) for row in rows
                if row.get(key) not in ("", None)
            ]
            if values:
                summary[f"{key}_macro"] = float(np.mean(values))
                summary[f"{key}_std"] = float(np.std(values, ddof=0))
            else:
                summary[f"{key}_macro"] = ""
                summary[f"{key}_std"] = ""

        macro_rows.append(summary)

    macro_columns = ["model", "fold_count"] + [
        field
        for key in metric_keys
        for field in (f"{key}_macro", f"{key}_std")
    ]

    write_csv(
        output_root / "macro_summary.csv",
        macro_rows,
        macro_columns,
    )

    write_csv(
        output_root / "per_class_metrics_all.csv",
        class_rows,
        [
            "model", "fold", "class", "map50", "map50_95",
            "precision_best_f1", "recall_best_f1",
            "tp", "fp", "fn",
            "precision_fixed", "recall_fixed", "f1_fixed",
        ],
    )

    write_csv(
        output_root / "error_cases_all.csv",
        error_rows,
        [
            "model", "fold", "image", "error_type",
            "true_class", "predicted_class", "iou", "confidence",
            "gt_bbox_xyxy", "pred_bbox_xyxy",
        ],
    )

    print("\nAggregate reports updated.")
    print("Completed model-fold evaluations:", len(fold_rows))


def run_one(model_name, fold, args):
    config = MODEL_REGISTRY[model_name]
    family = config["family"]

    output_dir = Path(args.output_dir) / model_name / fold

    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output sudah ada: {output_dir}. "
                "Gunakan --overwrite untuk mengulang."
            )
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir = Path("datasets/experiments/v2") / fold
    image_dir = dataset_dir / "test/images"
    label_dir = dataset_dir / "test/labels"

    coco_gt, image_paths = build_coco_ground_truth(image_dir, label_dir)

    gt_by_image = defaultdict(list)
    for ann in coco_gt.dataset["annotations"]:
        category_id = int(ann["category_id"])
        class_id = category_id - 1
        x, y, width, height = map(float, ann["bbox"])

        gt_by_image[int(ann["image_id"])].append({
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "bbox_xyxy": [x, y, x + width, y + height],
        })

    model, family, checkpoint, thresholds = load_model(
        model_name, fold, args
    )

    records = []
    coco_predictions = []

    print("\n==========================================")
    print(f"Progress 6: {model_name} | {fold}")
    print("Test images:", len(image_paths))
    print("Prediction confidence floor:", args.pred_conf)
    print("Fixed confidence:", args.fixed_conf)
    print("Evaluation IoU:", args.eval_iou)
    print("==========================================")

    try:
        for image_id, image_path in enumerate(image_paths, start=1):
            with Image.open(image_path) as image:
                image_width, image_height = image.size

            predictions = extract_predictions(
                model=model,
                family=family,
                image_path=image_path,
                image_width=image_width,
                image_height=image_height,
                thresholds=thresholds,
                args=args,
            )

            ground_truth = gt_by_image[image_id]

            for pred in predictions:
                x1, y1, x2, y2 = pred["bbox_xyxy"]
                class_id = pred["class_id"]

                coco_predictions.append({
                    "image_id": image_id,
                    "category_id": class_id + 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": pred["confidence"],
                })

            records.append({
                "image_id": image_id,
                "file_name": image_path.name,
                "image_path": str(image_path),
                "width": image_width,
                "height": image_height,
                "ground_truth": ground_truth,
                "predictions": predictions,
            })

            if image_id % 25 == 0 or image_id == len(image_paths):
                print(
                    f"Processed {image_id}/{len(image_paths)} images | "
                    f"predictions={len(coco_predictions)}"
                )

        if coco_predictions:
            metrics = evaluate_coco(
                coco_gt,
                coco_predictions,
                confidence_threshold=args.fixed_conf,
                iou_threshold=args.eval_iou,
            )
        else:
            fixed = evaluate_fixed_threshold(
                coco_gt,
                [],
                confidence_threshold=args.fixed_conf,
                iou_threshold=args.eval_iou,
            )

            empty_per_class = [
                {
                    "class": name,
                    "map@50": 0.0,
                    "map@50:95": 0.0,
                    "precision": 0.0,
                    "recall": 0.0,
                }
                for name in CLASS_NAMES
            ]
            empty_per_class.append({
                "class": "all",
                "map@50": 0.0,
                "map@50:95": 0.0,
                "precision": 0.0,
                "recall": 0.0,
            })

            metrics = {
                "map50": 0.0,
                "map75": 0.0,
                "map50_95": 0.0,
                "precision_best_f1": 0.0,
                "recall_best_f1": 0.0,
                "precision": fixed["precision"],
                "recall": fixed["recall"],
                "f1": fixed["f1"],
                "tp": fixed["tp"],
                "fp": fixed["fp"],
                "fn": fixed["fn"],
                "confidence_threshold": args.fixed_conf,
                "iou_threshold": args.eval_iou,
                "per_class": empty_per_class,
                "per_class_fixed": fixed["per_class"],
            }

        matrix, error_rows, error_image_counts = build_confusion_and_errors(
            records,
            model_name,
            fold,
            args.fixed_conf,
            args.eval_iou,
        )

        confusion_diagonal_tp = int(matrix[0, 0] + matrix[1, 1])
        if confusion_diagonal_tp != int(metrics["tp"]):
            raise RuntimeError(
                "Confusion matrix mismatch: "
                f"diagonal TP={confusion_diagonal_tp}, "
                f"evaluator TP={metrics['tp']}"
            )

        prediction_payload = {
            "model": model_name,
            "fold": fold,
            "checkpoint": str(checkpoint),
            "prediction_confidence_floor": args.pred_conf,
            "fixed_confidence_threshold": args.fixed_conf,
            "iou_threshold": args.eval_iou,
            "images": records,
            "coco_predictions": coco_predictions,
        }

        write_json(output_dir / "predictions.json", prediction_payload)

        class_rows = build_per_class_rows(metrics, model_name, fold)
        write_csv(
            output_dir / "per_class_metrics.csv",
            class_rows,
            [
                "model", "fold", "class", "map50", "map50_95",
                "precision_best_f1", "recall_best_f1",
                "tp", "fp", "fn",
                "precision_fixed", "recall_fixed", "f1_fixed",
            ],
        )

        write_csv(
            output_dir / "error_cases.csv",
            error_rows,
            [
                "model", "fold", "image", "error_type",
                "true_class", "predicted_class", "iou", "confidence",
                "gt_bbox_xyxy", "pred_bbox_xyxy",
            ],
        )

        save_confusion_matrix(output_dir, matrix, model_name, fold)
        save_error_visualizations(
            output_dir,
            records,
            error_image_counts,
            args.max_error_images,
        )

        gt_count = sum(len(r["ground_truth"]) for r in records)

        summary = {
            "model": model_name,
            "family": family,
            "fold": fold,
            "checkpoint": str(checkpoint),
            "image_count": len(image_paths),
            "ground_truth_objects": gt_count,
            "prediction_count": len(coco_predictions),
            "prediction_confidence_floor": args.pred_conf,
            "fixed_confidence_threshold": args.fixed_conf,
            "evaluation_iou_threshold": args.eval_iou,
            "yolo_image_size": args.yolo_imgsz if family == "yolo" else None,
            "yolo_nms_iou": args.yolo_nms_iou if family == "yolo" else None,
            "metrics": metrics,
            "confusion_matrix": matrix.tolist(),
            "error_case_count": len(error_rows),
            "error_image_count": len(error_image_counts),
        }

        write_json(output_dir / "metrics.json", summary)

        print("\n===== EVALUATION RESULT =====")
        for key in [
            "map50", "map75", "map50_95",
            "precision", "recall", "f1",
            "tp", "fp", "fn",
        ]:
            print(f"{key}: {metrics.get(key)}")

        print("Error cases:", len(error_rows))
        print("Saved to:", output_dir)

    finally:
        del model
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(
        description="Progress 6 final LODO test-set evaluation"
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_REGISTRY),
        default=list(MODEL_REGISTRY),
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        choices=FOLDS,
        default=FOLDS,
    )
    parser.add_argument("--output-dir", default="results/progress6")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pred-conf", type=float, default=0.001)
    parser.add_argument("--fixed-conf", type=float, default=0.25)
    parser.add_argument("--eval-iou", type=float, default=0.50)
    parser.add_argument("--yolo-imgsz", type=int, default=512)
    parser.add_argument("--yolo-nms-iou", type=float, default=0.70)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--max-error-images", type=int, default=30)
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    if not 0 < args.pred_conf <= 1:
        parser.error("--pred-conf harus di antara 0 dan 1")
    if not 0 <= args.fixed_conf <= 1:
        parser.error("--fixed-conf harus di antara 0 dan 1")
    if not 0 < args.eval_iou <= 1:
        parser.error("--eval-iou harus di antara 0 dan 1")

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    total = len(args.models) * len(args.folds)
    current = 0

    for model_name in args.models:
        for fold in args.folds:
            current += 1
            print(f"\n\nPROGRESS 6 RUN {current}/{total}")
            run_one(model_name, fold, args)
            aggregate_results(output_root)

    aggregate_results(output_root)

    print("\n==========================================")
    print("PROGRESS 6 EVALUATION COMPLETED")
    print("Output:", output_root.resolve())
    print("==========================================")


if __name__ == "__main__":
    main()
