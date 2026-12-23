from __future__ import annotations

import os
import sys
from pathlib import Path

import gradio as gr
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.demo.inference import (
    ENGINE,
    MODEL_LABELS,
    FOLD_LABELS,
    CLASS_NAMES,
    CONFIDENCE_THRESHOLD,
)


MODEL_CHOICES = [
    (MODEL_LABELS[key], key)
    for key in MODEL_LABELS
]

# Automatically select an available sample from the Pabrik test dataset.
DEFAULT_SAMPLE_DIR = (
    PROJECT_ROOT
    / "datasets/experiments/v2/lodo_1_pabrik/test/images"
)

sample_candidates = sorted(
    p for p in DEFAULT_SAMPLE_DIR.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    and p.is_file()
    and p.stat().st_size > 0
)

if not sample_candidates:
    raise FileNotFoundError(
        f"No valid sample images found in: {DEFAULT_SAMPLE_DIR}"
    )

DEFAULT_SAMPLE = sample_candidates[0]

print("Default demo sample:", DEFAULT_SAMPLE)
FOLD_CHOICES = [
    (f"{FOLD_LABELS[key]} — {key}", key)
    for key in FOLD_LABELS
]

TABLE_HEADERS = [
    "No.",
    "Class",
    "Confidence",
    "X1",
    "Y1",
    "X2",
    "Y2",
]



def preview_uploaded_image(file_path):
    """Display a preview without using the preview for inference."""
    if not file_path:
        return None

    path = Path(file_path)
    if not path.is_file():
        return None

    with Image.open(path) as image:
        return image.convert("RGB").copy()


def run_detection(image_path, model_name, fold):
    if not image_path:
        raise gr.Error("Silakan upload gambar TBS terlebih dahulu.")

    if not model_name or not fold:
        raise gr.Error("Silakan pilih model dan domain pengujian.")

    try:
        result = ENGINE.predict(
            image_path=image_path,
            model_name=model_name,
            fold=fold,
        )
    except Exception as exc:
        raise gr.Error(
            f"Inference gagal: {type(exc).__name__}: {exc}"
        ) from exc

    predictions = result["predictions"]

    count_unripe = sum(
        p["class_name"] == "Unripe" for p in predictions
    )
    count_ripe = sum(
        p["class_name"] == "Ripe" for p in predictions
    )

    table_rows = []

    for index, prediction in enumerate(
        sorted(
            predictions,
            key=lambda p: p["confidence"],
            reverse=True,
        ),
        start=1,
    ):
        x1, y1, x2, y2 = prediction["bbox_xyxy"]

        table_rows.append([
            index,
            prediction["class_name"],
            round(prediction["confidence"], 4),
            round(x1, 1),
            round(y1, 1),
            round(x2, 1),
            round(y2, 1),
        ])

    model_label = MODEL_LABELS[model_name]
    fold_label = FOLD_LABELS[fold]
    count_total = len(predictions)

    summary = f"""
## Detection Results

| Information | Result |
|---|---|
| Selected Model | **{model_label}** |
| Evaluation Fold | **{fold_label}** |
| Checkpoint | `{result["checkpoint"]}` |
| Device | {result["device"]} |
| Input Resolution | {result["image_width"]} × {result["image_height"]} px |
| Confidence Threshold | {CONFIDENCE_THRESHOLD:.2f} |
| Inference Time | **{result["latency_ms"]:.2f} ms** |

### Detection Summary

| Class | Number of detections |
|---|---:|
| Unripe | {count_unripe} |
| Ripe | {count_ripe} |
| **Total** | **{count_total}** |

### Notes

- Green boxes represent **Unripe** detections.
- Orange boxes represent **Ripe** detections.
- Confidence threshold is fixed at 0.25, following the fixed-threshold evaluation setting in Progress 6.
- Inference time measures the model prediction call and does not represent the full application response time.
"""

    return (
        result["image"],
        summary,
        table_rows,
    )


DESCRIPTION = """
A research prototype for cross-domain Fresh Fruit Bunch (FFB) ripeness
detection using RF-DETR and YOLO models.

Upload an oil palm FFB image, choose a benchmark model and an associated
LODO evaluation fold, then run detection.
"""

with gr.Blocks(
    title="Oil Palm FFB Ripeness Detection",
    theme=gr.themes.Soft(),
) as demo:

    gr.Markdown(
        """
        # Oil Palm FFB Ripeness Detection

        **Cross-Domain Benchmark: RF-DETR vs YOLO**

        This prototype demonstrates the two-class object detection
        experiment for oil palm Fresh Fruit Bunches.
        """
    )

    gr.Markdown(DESCRIPTION)

    with gr.Row():
        with gr.Column(scale=1):
            input_file = gr.File(
                value=str(DEFAULT_SAMPLE),
                label="Upload Original Oil Palm FFB Image",
                file_count="single",
                file_types=["image"],
                type="filepath",
            )

            input_preview = gr.Image(
                value=str(DEFAULT_SAMPLE),
                label="Input Image Preview (display only)",
                type="pil",
                interactive=False,
                height=350,
            )

            model_dropdown = gr.Dropdown(
                choices=MODEL_CHOICES,
                value="rfdetr_progress5_a1",
                label="Detection Model",
                info="Choose one of the four evaluated checkpoints.",
            )

            fold_dropdown = gr.Dropdown(
                choices=FOLD_CHOICES,
                value="lodo_1_pabrik",
                label="LODO Evaluation Fold",
                info=(
                    "Choose the held-out evaluation domain. "
                    "The corresponding fold checkpoint will be loaded."
                ),
            )

            detect_button = gr.Button(
                "Run Detection",
                variant="primary",
                size="lg",
            )

        with gr.Column(scale=1):
            output_image = gr.Image(
                label="Detection Visualization",
                type="pil",
                height=400,
            )

    summary_output = gr.Markdown(
        label="Detection Summary",
    )

    detections_table = gr.Dataframe(
        headers=TABLE_HEADERS,
        datatype=[
            "number",
            "str",
            "number",
            "number",
            "number",
            "number",
            "number",
        ],
        row_count=(0, "dynamic"),
        col_count=(7, "fixed"),
        interactive=False,
        label="Individual Detections",
    )

    input_file.change(
        fn=preview_uploaded_image,
        inputs=input_file,
        outputs=input_preview,
    )

    detect_button.click(
        fn=run_detection,
        inputs=[
            input_file,
            model_dropdown,
            fold_dropdown,
        ],
        outputs=[
            output_image,
            summary_output,
            detections_table,
        ],
        concurrency_limit=1,
    )

    gr.Markdown(
        """
        ---

        ### Research Scope and Limitations

        - The prototype uses two detection classes: **Unripe** and **Ripe**.
        - The model and fold selections refer to the checkpoints used in
          the corresponding LODO evaluation.
        - This application demonstrates research inference and is not
          intended to replace expert grading or operational harvesting decisions.
        - Results may vary depending on image quality, capture conditions,
          and differences between the uploaded image domain and training data.
        """
    )


if __name__ == "__main__":
    server_name = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    server_port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))

    print("Project root:", PROJECT_ROOT)
    print("Available models:", list(MODEL_LABELS))
    print("Available folds:", list(FOLD_LABELS))
    print("Confidence threshold:", CONFIDENCE_THRESHOLD)
    print("Gradio server:", f"http://{server_name}:{server_port}")

    demo.queue(
        default_concurrency_limit=1,
        max_size=8,
    )

    demo.launch(
        server_name=server_name,
        server_port=server_port,
        share=False,
        show_error=True,
    )
