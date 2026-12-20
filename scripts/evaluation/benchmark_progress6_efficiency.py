from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import time
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FOLDS = [
    "lodo_1_pabrik",
    "lodo_2_kalteng",
    "lodo_3_malaysia",
]

REGISTRY = {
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

OUTPUT_DIR = Path("results/progress6/efficiency")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sync_device(device):
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def count_parameters(module):
    return sum(p.numel() for p in module.parameters())


def profile_thop(module, resolution, device):
    """
    THOP reports MACs. Estimated FLOPs are reported as 2 * MACs.
    Unsupported/custom operators may cause profiling to fail.
    """
    result = {
        "thop_macs": None,
        "estimated_gflops_2x_macs": None,
        "thop_status": "not_run",
    }

    try:
        from thop import profile

        dummy = torch.zeros(
            1, 3, resolution, resolution,
            device=device,
            dtype=torch.float32,
        )

        original_mode = module.training
        module.eval()

        try:
            with torch.no_grad():
                macs, _ = profile(
                    module,
                    inputs=(dummy,),
                    verbose=False,
                )

            result["thop_macs"] = float(macs)
            result["estimated_gflops_2x_macs"] = (
                2.0 * float(macs) / 1e9
            )
            result["thop_status"] = "success"
        finally:
            module.train(original_mode)
            del dummy

    except Exception as exc:
        result["thop_status"] = (
            f"unsupported_or_failed: {type(exc).__name__}: {exc}"
        )

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def normalize_names(names):
    if isinstance(names, dict):
        values = [names.get(i, names.get(str(i))) for i in range(2)]
    else:
        values = list(names) if names is not None else []

    if len(values) != 2 or any(x is None for x in values):
        return None

    return [str(x).strip().lower() for x in values]


def validate_class_names(names, model_name, fold):
    actual = normalize_names(names)
    expected = ["unripe", "ripe"]

    if actual is not None and actual != expected:
        raise ValueError(
            f"Class mapping mismatch: {model_name}/{fold}: "
            f"{actual} vs {expected}"
        )

    print("Class mapping:", actual)


def load_benchmark_model(model_name, fold, args):
    config = REGISTRY[model_name]
    family = config["family"]
    checkpoint = Path(config["checkpoint"].format(fold=fold))

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    checkpoint_mb = checkpoint.stat().st_size / (1024 ** 2)
    setup_start = time.perf_counter()

    if family == "rfdetr":
        from rfdetr import RFDETR, ClassThresholds

        load_start = time.perf_counter()
        native = RFDETR.from_checkpoint(
            str(checkpoint),
            device=args.device,
        )
        model_load_s = time.perf_counter() - load_start

        core = native.model.model
        parameters = count_parameters(core)
        resolution = int(native.model_config.resolution)

        profile_start = time.perf_counter()
        thop = profile_thop(core, resolution, args.device)
        thop_s = time.perf_counter() - profile_start

        predictor_start = time.perf_counter()
        predictor = native.inference(
            compile=False,
            dtype=torch.float32,
        )
        predictor_setup_s = time.perf_counter() - predictor_start

        validate_class_names(
            getattr(native, "class_names", None),
            model_name,
            fold,
        )

        thresholds = ClassThresholds(
            {
                "Unripe": args.confidence,
                "Ripe": args.confidence,
            },
            default=float("inf"),
        )

        del native, core
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

        def infer(image_path):
            return predictor.predict(
                str(image_path),
                threshold=thresholds,
                include_source_image=False,
                antialias=False,
            )

        runtime_object = predictor

    else:
        from ultralytics import YOLO

        load_start = time.perf_counter()
        model = YOLO(str(checkpoint))
        model_load_s = time.perf_counter() - load_start

        core = model.model
        parameters = count_parameters(core)
        resolution = args.resolution

        validate_class_names(
            getattr(model, "names", None),
            model_name,
            fold,
        )

        profile_start = time.perf_counter()
        thop = profile_thop(core, resolution, args.device)
        thop_s = time.perf_counter() - profile_start

        predictor_setup_s = 0.0
        yolo_device = "0" if args.device.startswith("cuda") else "cpu"

        def infer(image_path):
            return model.predict(
                source=str(image_path),
                imgsz=resolution,
                conf=args.confidence,
                iou=args.nms_iou,
                max_det=300,
                device=yolo_device,
                verbose=False,
                augment=False,
            )[0]

        runtime_object = model

    total_setup_s = time.perf_counter() - setup_start

    return {
        "runtime": runtime_object,
        "infer": infer,
        "checkpoint": str(checkpoint),
        "checkpoint_size_mb": checkpoint_mb,
        "parameters": parameters,
        "parameters_m": parameters / 1e6,
        "resolution": resolution,
        "model_load_s": model_load_s,
        "predictor_setup_s": predictor_setup_s,
        "total_setup_s": total_setup_s,
        "thop_profile_s": thop_s,
        **thop,
    }


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


RESULT_FIELDS = [
    "model", "family", "fold", "checkpoint",
    "checkpoint_size_mb", "parameters", "parameters_m",
    "resolution", "batch_size", "dtype",
    "warmup_iterations", "benchmark_iterations",
    "input_images",
    "latency_mean_ms", "latency_median_ms",
    "latency_p95_ms", "latency_std_ms",
    "throughput_fps",
    "gpu_name",
    "gpu_baseline_allocated_mb",
    "gpu_peak_allocated_mb",
    "gpu_peak_increment_mb",
    "gpu_peak_reserved_mb",
    "model_load_s", "predictor_setup_s", "total_setup_s",
    "thop_macs", "estimated_gflops_2x_macs",
    "thop_status", "thop_profile_s",
]


def write_summary(rows):
    grouped = defaultdict(list)

    for row in rows:
        grouped[row["model"]].append(row)

    summary_rows = []

    numeric_fields = [
        "checkpoint_size_mb",
        "parameters_m",
        "estimated_gflops_2x_macs",
        "latency_mean_ms",
        "latency_median_ms",
        "latency_p95_ms",
        "latency_std_ms",
        "throughput_fps",
        "gpu_peak_allocated_mb",
        "gpu_peak_increment_mb",
        "gpu_peak_reserved_mb",
    ]

    for model, group in sorted(grouped.items()):
        out = {
            "model": model,
            "family": group[0]["family"],
            "fold_count": len(group),
        }

        for field in numeric_fields:
            values = [
                float(r[field])
                for r in group
                if r.get(field) not in ("", None)
            ]

            out[f"{field}_mean"] = (
                float(np.mean(values)) if values else ""
            )
            out[f"{field}_std"] = (
                float(np.std(values)) if values else ""
            )

        mean_latency = out["latency_mean_ms_mean"]
        out["fps_from_mean_latency"] = (
            1000.0 / mean_latency if mean_latency else ""
        )

        summary_rows.append(out)

    fields = [
        "model", "family", "fold_count",
        *[
            value
            for field in numeric_fields
            for value in (f"{field}_mean", f"{field}_std")
        ],
        "fps_from_mean_latency",
    ]

    write_csv(
        OUTPUT_DIR / "efficiency_macro_summary.csv",
        summary_rows,
        fields,
    )


def load_existing_rows():
    path = OUTPUT_DIR / "per_model_fold_efficiency.csv"
    if not path.exists():
        return []

    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def benchmark_one(model_name, fold, args):
    config = REGISTRY[model_name]
    family = config["family"]

    test_dir = Path("datasets/experiments/v2") / fold / "test/images"
    images = sorted(
        p for p in test_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXT
    )

    if not images:
        raise RuntimeError(f"No test images found: {test_dir}")

    images = images[:args.max_images]

    print("\n" + "=" * 68)
    print(f"EFFICIENCY: {model_name} | {fold}")
    print("Images:", len(images))
    print("Warm-up:", args.warmup)
    print("Measured:", args.iterations)
    print("=" * 68)

    model_info = load_benchmark_model(model_name, fold, args)
    infer = model_info["infer"]
    runtime = model_info["runtime"]

    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()

    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline_allocated = torch.cuda.memory_allocated()
        gpu_name = torch.cuda.get_device_name(0)
    else:
        baseline_allocated = 0
        gpu_name = "CPU"

    # Warm-up, with the same input rotation used by every model.
    for i in range(args.warmup):
        infer(images[i % len(images)])

    if use_cuda:
        torch.cuda.synchronize()
        baseline_allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

    latencies = []

    for i in range(args.iterations):
        image_path = images[i % len(images)]

        sync_device(args.device)
        start = time.perf_counter()

        infer(image_path)

        sync_device(args.device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies.append(elapsed_ms)

        if (i + 1) % 50 == 0 or i + 1 == args.iterations:
            print(
                f"Measured {i + 1}/{args.iterations} | "
                f"latest={elapsed_ms:.2f} ms"
            )

    if use_cuda:
        torch.cuda.synchronize()
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
    else:
        peak_allocated = 0
        peak_reserved = 0

    values = np.asarray(latencies, dtype=np.float64)
    mean_ms = float(np.mean(values))

    row = {
        "model": model_name,
        "family": family,
        "fold": fold,
        "checkpoint": model_info["checkpoint"],
        "checkpoint_size_mb": model_info["checkpoint_size_mb"],
        "parameters": model_info["parameters"],
        "parameters_m": model_info["parameters_m"],
        "resolution": model_info["resolution"],
        "batch_size": 1,
        "dtype": "FP32",
        "warmup_iterations": args.warmup,
        "benchmark_iterations": args.iterations,
        "input_images": len(images),
        "latency_mean_ms": mean_ms,
        "latency_median_ms": float(np.median(values)),
        "latency_p95_ms": float(np.percentile(values, 95)),
        "latency_std_ms": float(np.std(values, ddof=0)),
        "throughput_fps": 1000.0 / mean_ms if mean_ms > 0 else 0.0,
        "gpu_name": gpu_name,
        "gpu_baseline_allocated_mb": baseline_allocated / (1024 ** 2),
        "gpu_peak_allocated_mb": peak_allocated / (1024 ** 2),
        "gpu_peak_increment_mb": (
            max(0, peak_allocated - baseline_allocated) / (1024 ** 2)
        ),
        "gpu_peak_reserved_mb": peak_reserved / (1024 ** 2),
        "model_load_s": model_info["model_load_s"],
        "predictor_setup_s": model_info["predictor_setup_s"],
        "total_setup_s": model_info["total_setup_s"],
        "thop_macs": model_info["thop_macs"],
        "estimated_gflops_2x_macs": model_info["estimated_gflops_2x_macs"],
        "thop_status": model_info["thop_status"],
        "thop_profile_s": model_info["thop_profile_s"],
    }

    sample_file = OUTPUT_DIR / "latency_samples" / f"{model_name}_{fold}.csv"
    write_csv(
        sample_file,
        [{"iteration": i + 1, "latency_ms": float(v)}
         for i, v in enumerate(latencies)],
        ["iteration", "latency_ms"],
    )

    del infer, runtime, model_info
    gc.collect()

    if use_cuda:
        torch.cuda.empty_cache()

    print("\n===== BENCHMARK RESULT =====")
    for key in [
        "parameters_m", "estimated_gflops_2x_macs",
        "checkpoint_size_mb", "latency_mean_ms",
        "latency_median_ms", "latency_p95_ms",
        "throughput_fps", "gpu_peak_allocated_mb",
        "gpu_peak_increment_mb",
        "thop_status",
    ]:
        print(f"{key}: {row.get(key)}")

    return row


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(REGISTRY),
        default=list(REGISTRY),
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        choices=FOLDS,
        default=FOLDS,
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.70)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--max-images", type=int, default=50)
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    if args.warmup < 0 or args.iterations < 1 or args.max_images < 1:
        parser.error("Invalid warmup, iterations, or max-images value.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    existing = [] if args.overwrite else load_existing_rows()

    completed = {
        (row["model"], row["fold"]) for row in existing
    }

    for model_name in args.models:
        for fold in args.folds:
            if (model_name, fold) in completed:
                print(f"SKIP already benchmarked: {model_name}/{fold}")
                continue

            row = benchmark_one(model_name, fold, args)
            existing.append(row)

            write_csv(
                OUTPUT_DIR / "per_model_fold_efficiency.csv",
                existing,
                RESULT_FIELDS,
            )
            write_summary(existing)

    write_csv(
        OUTPUT_DIR / "per_model_fold_efficiency.csv",
        existing,
        RESULT_FIELDS,
    )
    write_summary(existing)

    print("\nEFFICIENCY BENCHMARK COMPLETED")
    print("Completed:", len(existing), "/ 12")
    print("Output:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
