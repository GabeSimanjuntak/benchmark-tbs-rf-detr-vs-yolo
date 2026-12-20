from pathlib import Path
import argparse
import sys
import yaml
import torch

from rfdetr import RFDETRSmall


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_DIR / "datasets" / "experiments" / "v2"

CONFIGS = {
    "tuning": PROJECT_DIR / "configs/progress5/tuning_rfdetr.yaml",
    "ablation": PROJECT_DIR / "configs/progress5/ablation_rfdetr.yaml",
}

MODEL_CLASS = RFDETRSmall

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_config(mode):
    path = CONFIGS[mode]
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_dataset(scenario, config):
    dataset_dir = DATASET_ROOT / scenario
    yaml_path = dataset_dir / "data.yaml"

    if not dataset_dir.is_dir() or not yaml_path.is_file():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {dataset_dir}")

    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    expected = config["dataset"]["class_names"]
    names = data.get("names")

    if isinstance(names, dict):
        actual = [names[i] for i in range(len(names))]
    else:
        actual = names

    if data.get("nc") != len(expected) or actual != expected:
        raise ValueError(f"Class mismatch pada {scenario}: {actual}")

    counts = {}

    for split in ("train", "val", "test"):
        image_dir = Path(data[split])
        if not image_dir.is_absolute():
            image_dir = dataset_dir / image_dir

        label_dir = image_dir.parent / "labels"

        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"Folder {split} tidak lengkap: {scenario}")

        images = {
            p.stem for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        }
        labels = {p.stem for p in label_dir.glob("*.txt")}

        if images != labels:
            raise ValueError(
                f"Image-label mismatch {scenario}/{split}: "
                f"missing={len(images-labels)}, orphan={len(labels-images)}"
            )

        counts[split] = len(images)

    return dataset_dir, counts


def get_variants(mode, config):
    section = config[mode]
    return section["variants"]


def get_output_dir(mode, variant, scenario):
    return PROJECT_DIR / "runs" / "progress5" / mode / variant / scenario


def run_experiment(mode, variant, scenario, config, dry_run=False):
    training = config["training"]
    dataset_dir, counts = validate_dataset(scenario, config)

    model_config = config["model"]
    output_dir = get_output_dir(mode, variant["name"], scenario)

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output sudah berisi file: {output_dir}")

    horizontal = (
        variant["horizontal_flip"]
        if mode == "ablation"
        else config["augmentation"]["horizontal_flip"]
    )

    if horizontal["enabled"]:
        aug_config = {
            "HorizontalFlip": {"p": horizontal["probability"]}
        }
    elif mode == "ablation":
        # Explicit NoOp keeps A1 on the same Albumentations backend as A0.
        aug_config = {"NoOp": {"p": 1.0}}
    else:
        aug_config = {}

    if mode == "tuning":
        lr = variant["lr"]
        lr_encoder = variant["lr_encoder"]
    else:
        lr = config["hyperparameters"]["lr"]
        lr_encoder = config["hyperparameters"]["lr_encoder"]

    print("\n" + "=" * 65)
    print(f"PROGRESS 5 - {mode.upper()}")
    print("=" * 65)
    print(f"Variant       : {variant['name']}")
    print(f"Scenario      : {scenario}")
    print(f"Model         : RF-DETR Small")
    print(f"Resolution    : {model_config['resolution']}")
    print(f"Epochs        : {training['epochs']}")
    print(f"LR            : {lr}")
    print(f"Encoder LR    : {lr_encoder}")
    print(f"Weight decay  : {training['weight_decay']}")
    print(f"HorizontalFlip: {horizontal['enabled']} (p={horizontal['probability']})")
    print(f"Augmentation backend: albumentations")
    print(f"Augmentation config: {aug_config}")
    print(f"Dataset       : {counts}")
    print(f"Output        : {output_dir}")
    print("=" * 65)

    if dry_run:
        print("DRY RUN - training tidak dijalankan.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    model = MODEL_CLASS()

    model.train(
        dataset_dir=str(dataset_dir),
        dataset_file="yolo",
        epochs=training["epochs"],
        batch_size=training["batch_size"],
        grad_accum_steps=training["grad_accum_steps"],
        num_workers=training["workers"],
        lr=lr,
        lr_encoder=lr_encoder,
        weight_decay=training["weight_decay"],
        optimizer=training["optimizer"],
        lr_scheduler=training["lr_scheduler"],
        lr_scheduler_kwargs=training["lr_scheduler_kwargs"],
        warmup_epochs=training["warmup_epochs"],
        amp_dtype=training["amp_dtype"],
        seed=config["experiment"]["seed"],
        resolution=model_config["resolution"],
        device="cuda",
        class_names=config["dataset"]["class_names"],
        aug_config=aug_config,
        scale_jitter=False,
        augmentation_backend="albumentations",
        multi_scale="off",
        eval_interval=training["eval_interval"],
        run_test=False,
        checkpoint_interval=training["checkpoint_interval"],
        output_dir=str(output_dir),
        early_stopping=False,
        use_ema=training["use_ema"],
        tensorboard=False,
        save_dataset_grids=False,
        notes={
            "experiment": config["experiment"]["name"],
            "variant": variant["name"],
            "scenario": scenario,
            "mode": mode,
            "dataset_version": config["dataset"]["version"],
            "run_test": False,
        },
    )

    print(f"\nSelesai: {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["tuning", "ablation"])
    parser.add_argument("--variant", default="all")
    parser.add_argument("--scenario", default="all")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = load_config(args.mode)

    if not torch.cuda.is_available() and not args.dry_run:
        raise RuntimeError("CUDA tidak tersedia.")

    variants = get_variants(args.mode, config)
    scenarios = config["dataset"]["scenarios"]

    if args.variant != "all":
        variants = [v for v in variants if v["name"] == args.variant]
        if not variants:
            raise ValueError(f"Variant tidak ditemukan: {args.variant}")

    if args.scenario != "all":
        if args.scenario not in scenarios:
            raise ValueError(f"Scenario tidak dikenal: {args.scenario}")
        scenarios = [args.scenario]

    print(f"Python : {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA   : {torch.cuda.is_available()}")

    for variant in variants:
        for scenario in scenarios:
            run_experiment(
                args.mode,
                variant,
                scenario,
                config,
                dry_run=args.dry_run,
            )


if __name__ == "__main__":
    main()
