# Benchmark Lintas Domain Deteksi Kematangan Tandan Buah Segar Kelapa Sawit: RF-DETR vs YOLO pada Data Pabrik dan Kebun

## 1. Deskripsi Project

Penelitian ini bertujuan untuk membandingkan kemampuan model object detection RF-DETR, YOLO11, dan YOLOv8 dalam mendeteksi tingkat kematangan Tandan Buah Segar (TBS) kelapa sawit pada lingkungan dan domain yang berbeda.

Penelitian berfokus pada kemampuan generalisasi model melalui pengujian lintas dataset dari lingkungan pabrik dan perkebunan di Indonesia serta Malaysia.

## 2. Tujuan Penelitian

1. Menyelaraskan taksonomi kelas dari tiga dataset publik.
2. Menguji generalisasi model pada skenario lintas domain.
3. Membandingkan performa RF-DETR, YOLO11, dan YOLOv8.
4. Mengevaluasi akurasi dan kecepatan inferensi model.

## 3. Dataset

1. TBS Pabrik Kalimantan Selatan (2023).
2. TBS Kebun Kalimantan Tengah (2025).
3. Outdoor Oil Palm Malaysia (2024).

## 4. Models

- RF-DETR
- YOLO11
- YOLOv8

## 5. Evaluation Metrics

- mAP@0.5
- mAP@0.5:0.95
- FPS (Frames Per Second)

## 6. Repository Structure

- `datasets/`: Dataset documentation.
- `notebooks/`: Experiment notebooks.
- `src/`: Source code.
- `configs/`: Experiment configurations.
- `results/`: Experiment results.
- `docs/`: Research documentation.

## 7. Research Environment

- Python
- Google Colab
- PyTorch
- GitHub

## 8. Project Status

Progress 1–6 completed. Progress 7 prototype implemented using Gradio, with four detection models and three LODO evaluation folds. The final scientific report and presentation are being prepared.

## 9. Interactive Demo

The project includes a Gradio prototype for demonstrating oil palm Fresh Fruit Bunch (FFB) ripeness detection.

### Available Models

- RF-DETR Small (Baseline)
- RF-DETR Small (No Horizontal Flip)
- YOLO11 Nano
- YOLOv8 Nano

### Evaluation Domains

- Pabrik — `lodo_1_pabrik`
- Kalteng — `lodo_2_kalteng`
- Malaysia — `lodo_3_malaysia`

The selected domain determines which corresponding LODO checkpoint is loaded. It does not imply that the model was trained exclusively on the selected held-out domain.

### Installation and Run

Activate the project virtual environment:

```bash
source .venv/bin/activate
```

Install Gradio:

```bash
python -m pip install gradio==6.34.0
```

Run the demo from the repository root:

```bash
python -m scripts.demo.app
```

Open `http://127.0.0.1:7860` in a browser.

For remote server access, use SSH port forwarding from your local computer:

```bash
ssh -L 7860:127.0.0.1:7860 USER@SERVER
```

Then open `http://localhost:7860`.

### Demo Outputs

The application displays:

- Uploaded input image and detection visualization.
- Selected model and LODO fold.
- Predicted class and confidence score.
- Number of Unripe and Ripe detections.
- Bounding-box coordinates.
- Individual model inference-call time.

The confidence threshold is 0.25, following the fixed-threshold operating point used in Progress 6.

### Scope and Limitations

The prototype detects two classes only: Unripe and Ripe. It is intended for research demonstration and not as a production harvesting decision system.

Single-image demo latency is not a substitute for the repeated efficiency benchmark reported in Progress 6.

## 10. Progress Reports

- [Progress 6 — Evaluation and Analysis](reports/progress6/PROGRESS6_REPORT.md)
- [Progress 7 — Prototype and Demonstration](reports/progress7/PROGRESS7_REPORT.md)
- [Progress 7 — Single-image comparison across domains](reports/progress7/single_image_comparison_all_domains.csv)
