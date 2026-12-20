from pathlib import Path
import csv
import gc

import torch
from thop import profile
from rfdetr import RFDETR
from ultralytics import YOLO

FLODS = ["lodo_1_pabrik"]

MODELS = {
    "rfdetr_small": (
        "rfdetr",
        "runs/baseline_v1/rfdetr/small/"
        "lodo_1_pabrik/checkpoint_best_ema.pth",
    ),
    "yolo11n": (
        "yolo",
        "runs/baseline_v1/yolo11n/"
        "lodo_1_pabrik/weights/best.pt",
    ),
    "yolov8n": (
        "yolo",
        "runs/baseline_v1/yolov8n/"
        "lodo_1_pabrik/weights/best.pt",
    ),
}

RESOLUTION = 512
OUTPUT = Path("results/progress6/efficiency/complexity_profile.csv")


def run_profile(name, family, checkpoint):
    print(f"\n===== {name} =====")
    path = Path(checkpoint)

    if not path.is_file():
        raise FileNotFoundError(path)

    if family == "rfdetr":
        native = RFDETR.from_checkpoint(str(path), device="cuda")
        module = native.model.model
        owner = native
    else:
        native = YOLO(str(path))
        module = native.model
        owner = native

    params = sum(p.numel() for p in module.parameters())
    parameter_device = next(module.parameters()).device
    parameter_dtype = next(module.parameters()).dtype

    print("Parameters:", params)
    print("Parameter device:", parameter_device)
    print("Parameter dtype:", parameter_dtype)

    result = {
        "model": name,
        "parameters": params,
        "parameters_m": params / 1e6,
        "profile_device": str(parameter_device),
        "macs": None,
        "estimated_gflops_2x_macs": None,
        "status": "",
    }

    original_training = module.training

    try:
        module.eval()

        dummy = torch.zeros(
            1, 3, RESOLUTION, RESOLUTION,
            device=parameter_device,
            dtype=parameter_dtype,
        )

        with torch.no_grad():
            macs, _ = profile(
                module,
                inputs=(dummy,),
                verbose=False,
            )

        result["macs"] = float(macs)
        result["estimated_gflops_2x_macs"] = float(macs) * 2 / 1e9
        result["status"] = "success"

        print(f"MACs: {macs / 1e9:.4f} GMAC")
        print(
            "Estimated GFLOPs (2 x MACs):",
            f"{result['estimated_gflops_2x_macs']:.4f}",
        )

        del dummy

    except Exception as exc:
        result["status"] = f"failed: {type(exc).__name__}: {exc}"
        print("THOP profiling failed:", repr(exc))

    finally:
        module.train(original_training)
        del module, owner
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return result


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for name, (family, checkpoint) in MODELS.items():
        rows.append(run_profile(name, family, checkpoint))

    fields = [
        "model",
        "parameters",
        "parameters_m",
        "profile_device",
        "macs",
        "estimated_gflops_2x_macs",
        "status",
    ]

    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print("\n===== COMPLEXITY PROFILE SUMMARY =====")
    for row in rows:
        print(row["model"], "->", row["status"])

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
