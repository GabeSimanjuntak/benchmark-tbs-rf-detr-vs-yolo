from pathlib import Path
from PIL import Image
from faster_coco_eval import COCO


CLASS_NAMES = {
    0: "Unripe",
    1: "Ripe",
}

YOLO_TO_COCO_CATEGORY = {
    0: 1,
    1: 2,
}


def build_coco_ground_truth(image_dir, label_dir):
    """
    Convert YOLO ground-truth labels into a COCO dataset.

    COCO category IDs:
        1 = Unripe
        2 = Ripe
    """

    image_dir = Path(image_dir)
    label_dir = Path(label_dir)

    if not image_dir.is_dir():
        raise FileNotFoundError(image_dir)

    if not label_dir.is_dir():
        raise FileNotFoundError(label_dir)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    image_paths = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in image_extensions
    )

    if not image_paths:
        raise ValueError(f"No images found in {image_dir}")

    images = []
    annotations = []

    annotation_id = 1

    for image_id, image_path in enumerate(image_paths, start=1):

        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            raise FileNotFoundError(
                f"Missing label for image: {image_path.name}"
            )

        with Image.open(image_path) as image:
            width, height = image.size

        images.append({
            "id": image_id,
            "file_name": image_path.name,
            "width": width,
            "height": height,
        })

        with label_path.open("r", encoding="utf-8") as file:
            lines = [line.strip() for line in file if line.strip()]

        for line_number, line in enumerate(lines, start=1):

            values = line.split()

            if len(values) != 5:
                raise ValueError(
                    f"Invalid label format: {label_path}, "
                    f"line {line_number}"
                )

            class_id = int(values[0])

            if class_id not in YOLO_TO_COCO_CATEGORY:
                raise ValueError(
                    f"Unknown class ID {class_id} in {label_path}"
                )

            x_center, y_center, box_width, box_height = map(
                float, values[1:]
            )

            if box_width <= 0 or box_height <= 0:
                raise ValueError(
                    f"Invalid bounding box in {label_path}"
                )

            x_min = (x_center - box_width / 2) * width
            y_min = (y_center - box_height / 2) * height

            x_min = max(0.0, x_min)
            y_min = max(0.0, y_min)

            pixel_width = min(
                box_width * width,
                width - x_min
            )

            pixel_height = min(
                box_height * height,
                height - y_min
            )

            if pixel_width <= 0 or pixel_height <= 0:
                raise ValueError(
                    f"Bounding box outside image: {label_path}"
                )

            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": YOLO_TO_COCO_CATEGORY[class_id],
                "bbox": [
                    x_min,
                    y_min,
                    pixel_width,
                    pixel_height,
                ],
                "area": pixel_width * pixel_height,
                "iscrowd": 0,
            })

            annotation_id += 1

    categories = [
        {"id": 1, "name": "Unripe"},
        {"id": 2, "name": "Ripe"},
    ]

    coco_gt = COCO()
    coco_gt.dataset = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    coco_gt.createIndex()

    print("COCO ground truth created")
    print("Images:", len(images))
    print("Annotations:", len(annotations))
    print("Categories:", len(categories))

    return coco_gt, image_paths

def detections_to_coco_results(image_id, detections):
    """
    Convert supervision.Detections into COCO detection records.
    """

    results = []

    if detections is None or len(detections) == 0:
        return results

    if detections.confidence is None:
        raise ValueError("Detection confidence is required")

    if detections.class_id is None:
        raise ValueError("Detection class_id is required")

    for box, confidence, class_id in zip(
        detections.xyxy,
        detections.confidence,
        detections.class_id,
    ):

        class_id = int(class_id)

        if class_id not in YOLO_TO_COCO_CATEGORY:
            raise ValueError(f"Unknown predicted class ID: {class_id}")

        x1, y1, x2, y2 = map(float, box)

        width = x2 - x1
        height = y2 - y1

        if width <= 0 or height <= 0:
            continue

        results.append({
            "image_id": int(image_id),
            "category_id": YOLO_TO_COCO_CATEGORY[class_id],
            "bbox": [x1, y1, width, height],
            "score": float(confidence),
        })

    return results
    

def evaluate_coco(
    coco_gt,
    predictions,
    confidence_threshold=0.25,
    iou_threshold=0.5,
):
    """
    Evaluate predictions using Faster COCO Eval and fixed thresholds.
    """

    if not predictions:
        raise ValueError("No predictions available for evaluation")

    # 1. COCO mAP evaluation
    coco_dt = coco_gt.loadRes(predictions)

    from faster_coco_eval import COCOeval_faster

    evaluator = COCOeval_faster(
        coco_gt,
        coco_dt,
        iouType="bbox",
        print_function=lambda *args, **kwargs: None,
    )

    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    metrics = evaluator.extended_metrics

    # 2. Fixed-threshold Precision, Recall, F1
    fixed_metrics = evaluate_fixed_threshold(
        coco_gt,
        predictions,
        confidence_threshold=confidence_threshold,
        iou_threshold=iou_threshold,
    )


    return {
        "map50": metrics["map"],
        "map75": (
            float(evaluator.stats[2])
            if getattr(evaluator, "stats", None) is not None
            and len(evaluator.stats) > 2
            else None
        ),
        "map50_95": metrics["class_map"][-1]["map@50:95"],
        "precision_best_f1": metrics["precision"],
        "recall_best_f1": metrics["recall"],
        "precision": fixed_metrics["precision"],
        "recall": fixed_metrics["recall"],
        "f1": fixed_metrics["f1"],
        "tp": fixed_metrics["tp"],
        "fp": fixed_metrics["fp"],
        "fn": fixed_metrics["fn"],
        "confidence_threshold": confidence_threshold,
        "iou_threshold": iou_threshold,
        "per_class": metrics["class_map"],
        "per_class_fixed": fixed_metrics["per_class"],
    }

def evaluate_fixed_threshold(
    coco_gt,
    predictions,
    confidence_threshold=0.25,
    iou_threshold=0.5,
):
    """Calculate per-class and macro Precision, Recall, F1, TP, FP, FN."""

    from collections import defaultdict

    def calculate_iou(box_a, box_b):
        ax1, ay1, aw, ah = box_a
        bx1, by1, bw, bh = box_b

        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh

        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = aw * ah + bw * bh - intersection

        return intersection / union if union > 0 else 0.0

    gt_by_image_class = defaultdict(list)
    pred_by_image_class = defaultdict(list)

    for ann in coco_gt.dataset["annotations"]:
        key = (ann["image_id"], ann["category_id"])
        gt_by_image_class[key].append(ann["bbox"])

    for pred in predictions:
        if pred["score"] >= confidence_threshold:
            key = (pred["image_id"], pred["category_id"])
            pred_by_image_class[key].append(pred)

    per_class = []

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for category in coco_gt.dataset["categories"]:
        category_id = category["id"]
        tp = fp = fn = 0

        for image in coco_gt.dataset["images"]:
            key = (image["id"], category_id)
            gt_boxes = gt_by_image_class[key]

            image_predictions = sorted(
                pred_by_image_class[key],
                key=lambda item: item["score"],
                reverse=True,
            )

            matched_gt = set()

            for pred in image_predictions:
                best_iou = 0.0
                best_index = None

                for index, gt_box in enumerate(gt_boxes):
                    if index in matched_gt:
                        continue

                    iou = calculate_iou(pred["bbox"], gt_box)

                    if iou > best_iou:
                        best_iou = iou
                        best_index = index

                if best_index is not None and best_iou >= iou_threshold:
                    tp += 1
                    matched_gt.add(best_index)
                else:
                    fp += 1

            fn += len(gt_boxes) - len(matched_gt)

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

        per_class.append({
            "class": category["name"],
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    return {
        "confidence_threshold": confidence_threshold,
        "iou_threshold": iou_threshold,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": sum(x["precision"] for x in per_class) / len(per_class),
        "recall": sum(x["recall"] for x in per_class) / len(per_class),
        "f1": sum(x["f1"] for x in per_class) / len(per_class),
        "per_class": per_class,
    }
