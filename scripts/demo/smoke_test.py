from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.demo.inference import (
    ENGINE,
    MODEL_LABELS,
    FOLD_LABELS,
)

DATASET_ROOT = ROOT / "datasets/experiments/v2"

passed = 0
failed = 0

try:
    for fold, fold_label in FOLD_LABELS.items():
        image_dir = DATASET_ROOT / fold / "test/images"

        images = sorted(image_dir.glob("*"))

        if not images:
            print(f"MISSING TEST IMAGE: {fold}")
            failed += len(MODEL_LABELS)
            continue

        sample = images[0]

        print(f"\nTEST FOLD: {fold_label}")
        print("Sample:", sample.name)

        for model_name, model_label in MODEL_LABELS.items():
            try:
                result = ENGINE.predict(
                    image_path=sample,
                    model_name=model_name,
                    fold=fold,
                )

                print(
                    f"PASS | {model_label:28s} | "
                    f"{len(result['predictions'])} detections | "
                    f"{result['latency_ms']:.2f} ms"
                )

                passed += 1

            except Exception as exc:
                print(
                    f"FAIL | {model_label} | "
                    f"{type(exc).__name__}: {exc}"
                )
                traceback.print_exc()
                failed += 1

finally:
    ENGINE.unload()

print("\n====================================")
print(f"SMOKE TEST RESULT: {passed}/12 passed")
print(f"Failed: {failed}")
print("====================================")

if failed:
    raise SystemExit(1)
