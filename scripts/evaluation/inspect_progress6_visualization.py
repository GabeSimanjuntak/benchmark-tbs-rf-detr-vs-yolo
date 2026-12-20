import inspect
import torch
from rfdetr import RFDETR
from ultralytics import YOLO

SAMPLE_FOLD = "lodo_1_pabrik"

def show_forward(label, module):
    print(f"\n--- {label}: {type(module).__name__} ---")
    try:
        print(inspect.getsource(type(module).forward))
    except Exception as exc:
        print("Source unavailable:", repr(exc))


print("=" * 70)
print("RF-DETR INTERNAL VISUALIZATION AUDIT")
print("=" * 70)

rf_path = (
    "runs/progress5/ablation/"
    "A1_without_horizontal_flip_albu/"
    f"{SAMPLE_FOLD}/checkpoint_best_ema.pth"
)

rf = RFDETR.from_checkpoint(rf_path, device="cpu")
core = rf.model.model

print("\nCandidate feature modules:")
for name, module in core.named_modules():
    if (
        name
        and len(name.split(".")) <= 4
        and any(
            key in name.lower()
            for key in [
                "backbone", "input_proj",
                "encoder", "decoder",
                "transformer",
            ]
        )
    ):
        print(name, "=>", type(module).__name__)

for name in [
    "transformer.decoder.layers.0.self_attn",
    "transformer.decoder.layers.0.cross_attn",
    "transformer.decoder.layers.0.cross_attn.attention_weights",
    "transformer.decoder.layers.0.cross_attn.sampling_offsets",
]:
    try:
        module = core.get_submodule(name)
        show_forward(name, module)
    except Exception as exc:
        print(name, "NOT FOUND:", repr(exc))

cross = core.get_submodule(
    "transformer.decoder.layers.0.cross_attn"
)
show_forward("MSDeformAttn", cross)

print("\n===== RF-DETR FORWARD SUMMARY =====")
print("Core class:", type(core).__name__)
print("Resolution:", rf.model_config.resolution)
print("Class names:", rf.class_names)

del cross, core, rf
import gc
gc.collect()

print("\n" + "=" * 70)
print("YOLO FEATURE MAP AUDIT")
print("=" * 70)

sample_image = sorted(
    __import__("pathlib").Path(
        f"datasets/experiments/v2/{SAMPLE_FOLD}/test/images"
    ).glob("*")
)[0]

for model_name, checkpoint, target_indices in [
    (
        "YOLO11n",
        "runs/baseline_v1/yolo11n/"
        f"{SAMPLE_FOLD}/weights/best.pt",
        [9, 10, 22],
    ),
    (
        "YOLOv8n",
        "runs/baseline_v1/yolov8n/"
        f"{SAMPLE_FOLD}/weights/best.pt",
        [9, 15, 21],
    ),
]:
    print(f"\n===== {model_name} =====")

    model = YOLO(checkpoint)
    core = model.model

    for idx, module in enumerate(core.model):
        if idx in target_indices:
            show_forward(f"Layer {idx}", module)

    print("Candidate layer indices:", target_indices)

    del model, core
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print("\nAUDIT COMPLETED")
