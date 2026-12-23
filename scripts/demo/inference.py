from __future__ import annotations

import gc
import hashlib
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluation.run_progress6 import (
    CLASS_NAMES,
    FOLDS,
    MODEL_REGISTRY,
    extract_predictions,
    load_model,
    validate_model_classes,
)

# Demo operating point follows Progress 6 fixed-threshold evaluation.
CONFIDENCE_THRESHOLD = 0.25
YOLO_IMAGE_SIZE = 512
YOLO_NMS_IOU = 0.70
MAX_DETECTIONS = 300

MODEL_LABELS = {
    "rfdetr_small_baseline": "RF-DETR Small (Baseline)",
    "rfdetr_progress5_a1": "RF-DETR Small (No Horizontal Flip)",
    "yolo11n": "YOLO11 Nano",
    "yolov8n": "YOLOv8 Nano",
}

FOLD_LABELS = {
    "lodo_1_pabrik": "Pabrik",
    "lodo_2_kalteng": "Kalteng",
    "lodo_3_malaysia": "Malaysia",
}

CLASS_COLORS = {
    "Unripe": (35, 190, 90),
    "Ripe": (245, 145, 35),
}


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_device_name(device: str) -> str:
    if device.startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "CPU"


class InferenceEngine:
    """
    Single-model cache:
    only one model/fold checkpoint is retained in memory at a time.
    """

    def __init__(self, device: str | None = None):
        self.device = device or get_device()

        self._lock = threading.RLock()
        self._cache_key = None
        self._model = None
        self._family = None
        self._checkpoint = None
        self._thresholds = None
        self._args = None

    def _release_model(self):
        old_model = self._model

        self._model = None
        self._family = None
        self._checkpoint = None
        self._thresholds = None
        self._args = None
        self._cache_key = None

        if old_model is not None:
            del old_model

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload(self):
        with self._lock:
            self._release_model()

    def _ensure_model(self, model_name: str, fold: str):
        if model_name not in MODEL_REGISTRY:
            raise ValueError(f"Model tidak dikenal: {model_name}")

        if fold not in FOLDS:
            raise ValueError(f"Fold tidak dikenal: {fold}")

        key = (model_name, fold, self.device)

        if self._cache_key == key and self._model is not None:
            return

        # Release previous model before loading another checkpoint.
        self._release_model()

        config = MODEL_REGISTRY[model_name]
        family = config["family"]

        checkpoint = (
            PROJECT_ROOT / config["checkpoint"].format(fold=fold)
        ).resolve()

        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Checkpoint tidak ditemukan: {checkpoint}"
            )

        args = SimpleNamespace(
            device=self.device,
            pred_conf=CONFIDENCE_THRESHOLD,
            yolo_imgsz=YOLO_IMAGE_SIZE,
            yolo_nms_iou=YOLO_NMS_IOU,
            max_det=MAX_DETECTIONS,
        )

        if family == "rfdetr":
            from rfdetr import RFDETR, ClassThresholds

            print(f"Loading native RF-DETR: {checkpoint}")

            native = RFDETR.from_checkpoint(
                str(checkpoint),
                device=self.device,
            )

            # Validate class mapping on the native checkpoint model.
            validate_model_classes(
                native,
                family,
                model_name,
                fold,
            )

            # Match the optimized predictor path used in Progress 6.
            predictor = native.inference(
                compile=False,
                dtype=torch.float32,
            )

            thresholds = ClassThresholds(
                {
                    "Unripe": CONFIDENCE_THRESHOLD,
                    "Ripe": CONFIDENCE_THRESHOLD,
                },
                default=float("inf"),
            )

            # Follow the benchmark's native-model release strategy.
            del native
            gc.collect()

            if self.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

            model = predictor

            print("RF-DETR optimized predictor ready.")

        else:
            print(f"Loading YOLO model: {checkpoint}")

            model, loaded_family, _, thresholds = load_model(
                model_name,
                fold,
                args,
            )

            if loaded_family != family:
                raise RuntimeError(
                    f"Model family mismatch: {loaded_family} != {family}"
                )

        self._model = model
        self._family = family
        self._checkpoint = checkpoint
        self._thresholds = thresholds
        self._args = args
        self._cache_key = key

    @staticmethod
    def _draw_predictions(image: Image.Image, predictions: list[dict]):
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)

        for item in sorted(
            predictions,
            key=lambda p: p["confidence"],
            reverse=True,
        ):
            x1, y1, x2, y2 = item["bbox_xyxy"]
            class_name = item["class_name"]
            confidence = item["confidence"]

            color = CLASS_COLORS.get(class_name, (255, 255, 255))

            box = (
                int(round(x1)),
                int(round(y1)),
                int(round(x2)),
                int(round(y2)),
            )

            draw.rectangle(box, outline=color, width=3)

            label = f"{class_name} {confidence:.2f}"
            text_box = draw.textbbox((0, 0), label)

            text_width = text_box[2] - text_box[0]
            text_height = text_box[3] - text_box[1]

            label_x = max(0, box[0])
            label_y = max(0, box[1] - text_height - 8)

            draw.rectangle(
                (
                    label_x,
                    label_y,
                    label_x + text_width + 8,
                    label_y + text_height + 6,
                ),
                fill=color,
            )

            draw.text(
                (label_x + 4, label_y + 2),
                label,
                fill=(20, 20, 20),
            )

        return annotated

    def predict(self, image_path, model_name: str, fold: str):
        if not image_path:
            raise ValueError("Silakan upload gambar terlebih dahulu.")

        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"File gambar tidak ditemukan: {image_path}"
            )

        with self._lock:
            self._ensure_model(model_name, fold)

            with Image.open(image_path) as source:
                image = source.convert("RGB")

            width, height = image.size

            start = time.perf_counter()

            image_sha256 = hashlib.sha256(
                image_path.read_bytes()
            ).hexdigest()

            print("\\n===== PROGRESS 7 INFERENCE AUDIT =====")
            print("Image path:", image_path.resolve())
            print("Image SHA256:", image_sha256)
            print("Model:", model_name)
            print("Family:", self._family)
            print("Checkpoint:", self._checkpoint)
            print("Confidence threshold:", CONFIDENCE_THRESHOLD)
            print("Predictor type:", type(self._model).__name__)

            predictions = extract_predictions(
                model=self._model,
                family=self._family,
                image_path=str(image_path),
                image_width=width,
                image_height=height,
                thresholds=self._thresholds,
                args=self._args,
            )

            latency_ms = (time.perf_counter() - start) * 1000.0

            print("Detection count:", len(predictions))
            for index, item in enumerate(predictions, start=1):
                print(
                    f"Detection {index}: "
                    f"class={item['class_name']} "
                    f"confidence={item['confidence']:.6f} "
                    f"bbox={item['bbox_xyxy']}"
                )
            print("===== END INFERENCE AUDIT =====\\n")

            annotated = self._draw_predictions(
                image,
                predictions,
            )

            checkpoint_relative = self._checkpoint.relative_to(
                PROJECT_ROOT.resolve()
            )

            return {
                "image": annotated,
                "predictions": predictions,
                "latency_ms": latency_ms,
                "model_name": model_name,
                "fold": fold,
                "checkpoint": checkpoint_relative.as_posix(),
                "device": get_device_name(self.device),
                "image_width": width,
                "image_height": height,
            }


# One shared engine for the Gradio application.
ENGINE = InferenceEngine()
