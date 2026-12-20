from __future__ import annotations

import csv
import gc
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from rfdetr import RFDETR, ClassThresholds
from ultralytics import YOLO

ROOT = Path("results/progress6")
OUTPUT = ROOT / "visualizations"

FOLDS = [
    "lodo_1_pabrik",
    "lodo_2_kalteng",
    "lodo_3_malaysia",
]

MODELS = {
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
        "layers": [9, 10, 22],
    },
    "yolov8n": {
        "family": "yolo",
        "checkpoint": "runs/baseline_v1/yolov8n/{fold}/weights/best.pt",
        "layers": [9, 15, 21],
    },
}

CLASS_NAMES = ["Unripe", "Ripe"]
CONFIDENCE = 0.25
NMS_IOU = 0.70


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def select_representative(model_name, fold):
    folder = ROOT / model_name / fold

    predictions_data = read_json(folder / "predictions.json")
    records = predictions_data["images"]

    error_counts = Counter()

    with (folder / "error_cases.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        for row in csv.DictReader(f):
            error_counts[row["image"]] += 1

    if error_counts:
        selected_name, error_count = error_counts.most_common(1)[0]
    else:
        selected_name, error_count = records[0]["file_name"], 0

    selected = next(
        (r for r in records if r["file_name"] == selected_name),
        None,
    )

    if selected is None:
        raise RuntimeError(
            f"Image {selected_name} not found in predictions: {model_name}/{fold}"
        )

    return selected, error_count


def draw_predictions(record, output_path):
    image_path = Path(record["image_path"])

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    draw = ImageDraw.Draw(image)

    # Ground truth: green.
    for item in record["ground_truth"]:
        x1, y1, x2, y2 = item["bbox_xyxy"]
        draw.rectangle((x1, y1, x2, y2), outline=(0, 255, 0), width=3)
        draw.text(
            (x1, max(0, y1 - 14)),
            f"GT: {item['class_name']}",
            fill=(0, 255, 0),
        )

    # Predictions: red.
    for item in record["predictions"]:
        if item["confidence"] < CONFIDENCE:
            continue

        x1, y1, x2, y2 = item["bbox_xyxy"]
        draw.rectangle((x1, y1, x2, y2), outline=(255, 50, 50), width=3)
        draw.text(
            (x1, min(image.height - 12, y2 + 2)),
            f"Pred: {item['class_name']} {item['confidence']:.2f}",
            fill=(255, 50, 50),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=94)


def normalize_map(array):
    array = np.asarray(array, dtype=np.float32)
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)

    low, high = np.percentile(array, [1, 99])

    if high <= low:
        return np.zeros_like(array)

    return np.clip((array - low) / (high - low), 0, 1)


def save_heatmap_overlay(image_path, heatmap, output_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    heatmap = normalize_map(heatmap)

    heat_img = Image.fromarray(
        np.uint8(heatmap * 255)
    ).resize(image.size, Image.Resampling.BILINEAR)

    cmap = matplotlib.colormaps["turbo"]
    color_array = cmap(np.asarray(heat_img) / 255.0)[..., :3]
    color_array = np.uint8(color_array * 255)

    color_img = Image.fromarray(color_array)
    overlay = Image.blend(image, color_img, alpha=0.45)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(output_path, quality=94)

    # Also save the standalone attention/activation map.
    standalone = output_path.with_name(
        output_path.stem + "_map.png"
    )
    plt.imsave(standalone, heatmap, cmap="turbo", vmin=0, vmax=1)


def save_attention_distribution(native, image_path, output_dir):
    core = native.model.model
    decoder_layers = core.transformer.decoder.layers
    last_index = len(decoder_layers) - 1

    cross_attn = decoder_layers[last_index].cross_attn

    state = {
        "args": None,
        "weights": None,
        "offsets": None,
    }

    def capture_inputs(module, args):
        state["args"] = args

    def capture_weights(module, inputs, output):
        state["weights"] = output.detach()

    def capture_offsets(module, inputs, output):
        state["offsets"] = output.detach()

    hooks = [
        cross_attn.register_forward_pre_hook(capture_inputs),
        cross_attn.attention_weights.register_forward_hook(capture_weights),
        cross_attn.sampling_offsets.register_forward_hook(capture_offsets),
    ]

    thresholds = ClassThresholds(
        {"Unripe": CONFIDENCE, "Ripe": CONFIDENCE},
        default=float("inf"),
    )

    try:
        with torch.inference_mode():
            native.predict(
                str(image_path),
                threshold=thresholds,
                include_source_image=False,
                antialias=False,
            )
    finally:
        for handle in hooks:
            handle.remove()

    if any(state[key] is None for key in ("args", "weights", "offsets")):
        raise RuntimeError(
            "RF-DETR attention hooks tidak menangkap semua tensor yang dibutuhkan."
        )

    query, reference_points, _, spatial_shapes = state["args"][:4]

    batch, query_count, _ = query.shape
    heads = cross_attn.n_heads
    levels = cross_attn.n_levels
    points = cross_attn.n_points

    weights = state["weights"].reshape(
        batch, query_count, heads, levels * points
    ).softmax(dim=-1).reshape(
        batch, query_count, heads, levels, points
    )

    offsets = state["offsets"].reshape(
        batch, query_count, heads, levels, points, 2
    )

    if reference_points.shape[-1] == 2:
        normalizer = torch.stack(
            [spatial_shapes[..., 1], spatial_shapes[..., 0]],
            dim=-1,
        ).to(dtype=offsets.dtype)

        locations = (
            reference_points[:, :, None, :, None, :]
            + offsets / normalizer[None, None, None, :, None, :]
        )

    elif reference_points.shape[-1] == 4:
        locations = (
            reference_points[:, :, None, :, None, :2]
            + offsets / points
            * reference_points[:, :, None, :, None, 2:]
            * 0.5
        )

    else:
        raise ValueError(
            f"Reference point dimension unsupported: {reference_points.shape[-1]}"
        )

    weights_np = weights[0].float().cpu().numpy()
    locations_np = locations[0].float().cpu().numpy()
    spatial_np = spatial_shapes.int().cpu().numpy()

    with Image.open(image_path) as source:
        original_width, original_height = source.size

    combined = np.zeros(
        (original_height, original_width),
        dtype=np.float32,
    )

    level_maps = []

    for level, (height, width) in enumerate(spatial_np):
        # locations: query, heads, levels, points, xy
        current_locations = locations_np[:, :, level, :, :]
        current_weights = weights_np[:, :, level, :]

        x = current_locations[..., 0].reshape(-1)
        y = current_locations[..., 1].reshape(-1)
        w = current_weights.reshape(-1)

        attention_map, _, _ = np.histogram2d(
            y,
            x,
            bins=(int(height), int(width)),
            range=((0, 1), (0, 1)),
            weights=w,
        )

        level_maps.append(attention_map)

        image_map = Image.fromarray(
            attention_map.astype(np.float32),
            mode="F",
        ).resize(
            (original_width, original_height),
            Image.Resampling.BILINEAR,
        )

        combined += np.asarray(image_map, dtype=np.float32)

    if combined.max() <= 0:
        raise RuntimeError("RF-DETR attention map kosong.")

    combined = normalize_map(combined)

    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(
        output_dir / "rfdetr_deformable_attention.npy",
        combined,
    )

    np.savez_compressed(
        output_dir / "rfdetr_attention_levels.npz",
        **{f"level_{i}": value for i, value in enumerate(level_maps)},
    )

    save_heatmap_overlay(
        image_path,
        combined,
        output_dir / "rfdetr_deformable_attention_overlay.jpg",
        "Aggregated decoder deformable cross-attention",
    )

    return {
        "decoder_layer": last_index,
        "levels": levels,
        "heads": heads,
        "points_per_level": points,
    }


def collect_tensors(value):
    if torch.is_tensor(value):
        return [value]

    if isinstance(value, (tuple, list)):
        result = []
        for item in value:
            result.extend(collect_tensors(item))
        return result

    if isinstance(value, dict):
        result = []
        for item in value.values():
            result.extend(collect_tensors(item))
        return result

    return []


def tensor_to_activation(tensor):
    tensor = tensor.detach().float().cpu()

    if tensor.ndim == 4:
        activation = tensor[0].abs().mean(dim=0)

    elif tensor.ndim == 3:
        activation = tensor[0].abs().mean(dim=0)

    elif tensor.ndim == 2:
        activation = tensor.abs().mean(dim=0)[None, :]

    else:
        raise ValueError(
            f"Unsupported activation dimensions: {tuple(tensor.shape)}"
        )

    return activation.numpy()


def capture_yolo_features(model, image_path, layer_indices, output_dir):
    core = model.model
    captured = {}
    handles = []

    def make_hook(name):
        def hook(module, inputs, output):
            tensors = collect_tensors(output)
            if tensors:
                captured[name] = tensors[0].detach().cpu()
        return hook

    # Intermediate backbone/neck layers.
    for index in layer_indices:
        handle = core.model[index].register_forward_hook(
            make_hook(f"layer_{index}_{type(core.model[index]).__name__}")
        )
        handles.append(handle)

    # Detection head input: normally three feature scales.
    detect_module = core.model[-1]

    def detect_pre_hook(module, inputs):
        tensors = collect_tensors(inputs)
        for index, tensor in enumerate(tensors):
            captured[f"detect_input_P{index + 3}"] = tensor.detach().cpu()

    handles.append(
        detect_module.register_forward_pre_hook(detect_pre_hook)
    )

    try:
        with torch.inference_mode():
            model.predict(
                source=str(image_path),
                imgsz=512,
                conf=CONFIDENCE,
                iou=NMS_IOU,
                max_det=300,
                device=0 if torch.cuda.is_available() else "cpu",
                verbose=False,
                augment=False,
            )
    finally:
        for handle in handles:
            handle.remove()

    if not captured:
        raise RuntimeError("Tidak ada YOLO feature map yang tertangkap.")

    output_dir.mkdir(parents=True, exist_ok=True)

    summary = []

    for name, tensor in captured.items():
        activation = tensor_to_activation(tensor)

        np.save(
            output_dir / f"{name}_activation.npy",
            activation,
        )

        save_heatmap_overlay(
            image_path,
            activation,
            output_dir / f"{name}_overlay.jpg",
            name,
        )

        summary.append({
            "layer": name,
            "tensor_shape": list(tensor.shape),
        })

    (output_dir / "feature_map_metadata.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    return summary


def visualize_one(model_name, fold):
    config = MODELS[model_name]
    family = config["family"]

    record, error_count = select_representative(model_name, fold)
    image_path = Path(record["image_path"])

    output_dir = OUTPUT / model_name / fold
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print(f"{model_name} | {fold}")
    print("Selected image:", record["file_name"])
    print("Error count:", error_count)
    print("=" * 65)

    draw_predictions(
        record,
        output_dir / "ground_truth_vs_predictions.jpg",
    )

    checkpoint = config["checkpoint"].format(fold=fold)

    if family == "rfdetr":
        model = RFDETR.from_checkpoint(
            checkpoint,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )

        metadata = save_attention_distribution(
            model,
            image_path,
            output_dir,
        )

        print("RF-DETR attention:", metadata)

        del model

    else:
        model = YOLO(checkpoint)

        metadata = capture_yolo_features(
            model,
            image_path,
            config["layers"],
            output_dir,
        )

        print("YOLO feature maps:")
        for item in metadata:
            print(" ", item)

        del model

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": model_name,
        "fold": fold,
        "image": record["file_name"],
        "error_count": error_count,
        "output_dir": str(output_dir),
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA tidak tersedia. Periksa environment GPU.")

    results = []

    for model_name in MODELS:
        for fold in FOLDS:
            results.append(visualize_one(model_name, fold))

    OUTPUT.mkdir(parents=True, exist_ok=True)

    with (OUTPUT / "visualization_samples.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model", "fold", "image",
                "error_count", "output_dir",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nVISUALIZATION COMPLETED")
    print("Samples:", len(results))
    print("Output:", OUTPUT.resolve())


if __name__ == "__main__":
    main()
