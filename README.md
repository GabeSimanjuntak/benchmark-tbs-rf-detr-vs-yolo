# Cross-Domain Benchmark for Oil Palm FFB Ripeness Detection
### RF-DETR vs. YOLO on Mill and Plantation Datasets

<p align="left">
  <img src="https://img.shields.io/badge/Research-Computer%20Vision-blue" alt="Research">
  <img src="https://img.shields.io/badge/Task-Object%20Detection-orange" alt="Object Detection">
  <img src="https://img.shields.io/badge/Progress-1--7%20Completed-success" alt="Progress">
  <img src="https://img.shields.io/badge/Demo-Gradio-orange" alt="Gradio">
</p>

## Overview

This project investigates the cross-domain generalization of deep learning
object detection models for oil palm Fresh Fruit Bunch (FFB) ripeness detection.

The study benchmarks **RF-DETR, YOLO11, and YOLOv8** using three public datasets
collected from different environments in Indonesia and Malaysia:

- Palm oil mill environments in South Kalimantan, Indonesia.
- Oil palm plantations in Central Kalimantan, Indonesia.
- Outdoor oil palm plantations in Malaysia.

The main focus is to evaluate how well object detection models perform when
tested across different datasets, environments, and acquisition conditions.

In addition to detection performance, the research compares model inference
efficiency to understand the trade-off between accuracy and speed.

## Research Objectives

1. **Class Taxonomy Harmonization**  
   Align the annotation taxonomies of three publicly available datasets into
   a consistent detection task.

2. **Cross-Domain Generalization**  
   Evaluate model generalization across mill and plantation environments using
   a Leave-One-Dataset-Out (LODO) evaluation strategy.

3. **Model Benchmarking**  
   Compare RF-DETR with YOLO11 and YOLOv8 under the same evaluation framework.

4. **Performance and Efficiency Analysis**  
   Analyze detection accuracy, cross-domain performance, inference latency,
   and throughput.

## Datasets

The research uses three public datasets representing different locations and
data acquisition environments.

| Dataset | Location | Environment | Publication |
|---|---|---|---|
| Palm Oil FFB at Mill | South Kalimantan, Indonesia | Mill / indoor | Scientific Data, 2023 |
| Oil Palm Plantation Dataset | Central Kalimantan, Indonesia | Plantation / outdoor | Scientific Data, 2025 |
| Outdoor Oil Palm Dataset | Malaysia | Plantation / outdoor | Data in Brief, 2024 |

### Dataset Sources

1. **South Kalimantan Mill Dataset**  
   [Scientific Data (2023)](https://www.nature.com/articles/s41597-023-01958-x)

2. **Central Kalimantan Plantation Dataset**  
   [Scientific Data (2025)](https://doi.org/10.1038/s41597-025-05227-x)

3. **Malaysia Outdoor Oil Palm Dataset**  
   [Zenodo Dataset (2024)](https://zenodo.org/records/11114885)

### Target Classes

The final detection task uses two harmonized classes:

| Class ID | Class Name | Description |
|---|---|---|
| 0 | Unripe | Unripe fresh fruit bunch |
| 1 | Ripe | Ripe fresh fruit bunch |

The harmonized labels are used consistently by the evaluated models and
the interactive demonstration.

## Models

The benchmark includes four model configurations:

| Model | Configuration | Role |
|---|---|---|
| RF-DETR Small | Baseline | Main detection model |
| RF-DETR Small | A1 — Without Horizontal Flip | Ablation experiment |
| YOLO11 Nano | YOLO11n | Baseline comparison |
| YOLOv8 Nano | YOLOv8n | Baseline comparison |

All configurations are evaluated using the project's LODO folds.

## Evaluation Protocol

The research adopts a **Leave-One-Dataset-Out (LODO)** evaluation strategy
to investigate generalization across different data domains.

Three evaluation folds are used:

| Fold | Domain | Dataset Environment |
|---|---|---|
| `lodo_1_pabrik` | Pabrik | South Kalimantan mill |
| `lodo_2_kalteng` | Kalteng | Central Kalimantan plantation |
| `lodo_3_malaysia` | Malaysia | Malaysian outdoor plantation |

Each fold represents a different domain evaluation setting. In the demo,
selecting a domain loads the corresponding model checkpoint for that fold.
It does not mean that the model was trained exclusively on the selected
held-out domain.

### Evaluation Metrics

**Detection performance**

- mAP@0.5
- mAP@0.75
- mAP@0.5:0.95
- Precision
- Recall
- F1-score

**Inference efficiency**

- Inference latency (milliseconds)
- FPS (Frames Per Second)
- Model size
- Model parameter count
- Memory usage, where measured

The full benchmark results and their interpretation are documented in
the Progress 6 report.

## Interactive Demo

A Gradio-based application is provided to demonstrate the trained detection
models on user-uploaded FFB images.

The application supports all four model configurations across the three
LODO evaluation folds.

### Demo Features

- Upload an input image for inference.
- Select one of four detection models.
- Select one of three LODO evaluation folds.
- Visualize predicted bounding boxes.
- Display predicted class labels and confidence scores.
- Show the number of Unripe and Ripe detections.
- Display bounding-box coordinates and inference-call time.

The demo uses a confidence threshold of **0.25**, following the fixed-threshold
operating point used in Progress 6.

### Demo Screenshots

The following gallery contains all 12 model-fold combinations tested in
the application.

<details>
<summary><strong>View all 12 demo screenshots</strong></summary>

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Pabrik</th>
      <th>Kalteng</th>
      <th>Malaysia</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>RF-DETR Small (Baseline)</th>
      <td><a href="reports/progress7/screenshots/RF-DETR%20Small%20%28Baseline%29_Pabrik.png"><img src="reports/progress7/screenshots/RF-DETR%20Small%20%28Baseline%29_Pabrik.png" alt="RF-DETR Baseline - Pabrik" width="240"></a></td>
      <td><a href="reports/progress7/screenshots/RF-DETR%20Small%20%28Baseline%29_Kalteng.png"><img src="reports/progress7/screenshots/RF-DETR%20Small%20%28Baseline%29_Kalteng.png" alt="RF-DETR Baseline - Kalteng" width="240"></a></td>
      <td><a href="reports/progress7/screenshots/RF-DETR%20Small%20%28Baseline%29_Malaysia.png"><img src="reports/progress7/screenshots/RF-DETR%20Small%20%28Baseline%29_Malaysia.png" alt="RF-DETR Baseline - Malaysia" width="240"></a></td>
    </tr>
    <tr>
      <th>RF-DETR Small (No Horizontal Flip)</th>
      <td><a href="reports/progress7/screenshots/RF-DETR%20Small%20%28No%20Horizontal%20Flip%29_Pabrik.png"><img src="reports/progress7/screenshots/RF-DETR%20Small%20%28No%20Horizontal%20Flip%29_Pabrik.png" alt="RF-DETR A1 - Pabrik" width="240"></a></td>
      <td><a href="reports/progress7/screenshots/RF-DETR%20Small%20%28No%20Horizontal%20Flip%29_Kalteng.png"><img src="reports/progress7/screenshots/RF-DETR%20Small%20%28No%20Horizontal%20Flip%29_Kalteng.png" alt="RF-DETR A1 - Kalteng" width="240"></a></td>
      <td><a href="reports/progress7/screenshots/RF-DETR%20Small%20%28No%20Horizontal%20Flip%29_Malaysia.png"><img src="reports/progress7/screenshots/RF-DETR%20Small%20%28No%20Horizontal%20Flip%29_Malaysia.png" alt="RF-DETR A1 - Malaysia" width="240"></a></td>
    </tr>
    <tr>
      <th>YOLO11 Nano</th>
      <td><a href="reports/progress7/screenshots/YOLO11%20Nano_Pabrik.png"><img src="reports/progress7/screenshots/YOLO11%20Nano_Pabrik.png" alt="YOLO11 Nano - Pabrik" width="240"></a></td>
      <td><a href="reports/progress7/screenshots/YOLO11%20Nano_Kalteng.png"><img src="reports/progress7/screenshots/YOLO11%20Nano_Kalteng.png" alt="YOLO11 Nano - Kalteng" width="240"></a></td>
      <td><a href="reports/progress7/screenshots/YOLO11%20Nano_Malaysia.png"><img src="reports/progress7/screenshots/YOLO11%20Nano_Malaysia.png" alt="YOLO11 Nano - Malaysia" width="240"></a></td>
    </tr>
    <tr>
      <th>YOLOv8 Nano</th>
      <td><a href="reports/progress7/screenshots/YOLOv8%20Nano_Pabrik.png"><img src="reports/progress7/screenshots/YOLOv8%20Nano_Pabrik.png" alt="YOLOv8 Nano - Pabrik" width="240"></a></td>
      <td><a href="reports/progress7/screenshots/YOLOv8%20Nano_Kalteng.png"><img src="reports/progress7/screenshots/YOLOv8%20Nano_Kalteng.png" alt="YOLOv8 Nano - Kalteng" width="240"></a></td>
      <td><a href="reports/progress7/screenshots/YOLOv8%20Nano_Malaysia.png"><img src="reports/progress7/screenshots/YOLOv8%20Nano_Malaysia.png" alt="YOLOv8 Nano - Malaysia" width="240"></a></td>
    </tr>
  </tbody>
</table>

</details>

### Running the Demo

The demo is designed to run in the project's configured Python environment,
where the model dependencies and checkpoints are available.

**1. Activate the virtual environment**

```bash
source .venv/bin/activate
```

**2. Install Gradio**

```bash
python -m pip install gradio==6.34.0
```

**3. Start the application**

Run from the repository root:

```bash
python -m scripts.demo.app
```

**4. Open the application**

Navigate to:

`http://127.0.0.1:7860`

### Remote Server Access

To access the application from a local computer when it is running on a
remote server, create an SSH tunnel:

```bash
ssh -L 7860:127.0.0.1:7860 USER@SERVER
```

Then open `http://localhost:7860` in the local browser.

### Demo Scope and Limitations

- The prototype supports two detection classes: Unripe and Ripe.
- The selected fold determines which corresponding checkpoint is loaded.
- Single-image inference time is for demonstration purposes only.
- Single-image demo latency must not be interpreted as the repeated
  efficiency benchmark.
- The application is a research prototype, not a production system for
  automated harvesting decisions.

## Repository Structure

```text
benchmark-tbs-rf-detr-vs-yolo/
├── configs/                  # Experiment configurations
├── datasets/                 # Dataset documentation and metadata
├── docs/                     # Research documentation
├── notebooks/                # Experiment notebooks
├── reports/
│   ├── progress6/            # Evaluation and analysis report
│   └── progress7/
│       ├── screenshots/      # 12 demo screenshots
│       ├── single_image/     # Per-domain demo evaluation outputs
│       ├── PROGRESS7_REPORT.md
│       ├── single_image_comparison_all_domains.csv
│       └── single_image_detections_all_domains.csv
├── results/                  # Experiment outputs
├── scripts/
│   └── demo/                 # Gradio application and inference utilities
├── src/                      # Research and model source code
└── README.md
```

## Research Environment

The experiments and prototype were developed using the following environment:

| Component | Version / Configuration |
|---|---|
| Programming Language | Python 3.14.4 |
| Deep Learning Framework | PyTorch 2.14.0 |
| RF-DETR | 1.12.1 |
| Ultralytics | 8.4.215 |
| Gradio | 6.34.0 |
| CUDA | 12.6 |
| Benchmark GPU | NVIDIA H200 MIG |
| Version Control | Git and GitHub |

## Project Progress

| Progress | Description | Status |
|---|---|---|
| Progress 1 | Problem formulation and research planning | Completed |
| Progress 2 | Dataset exploration and preparation | Completed |
| Progress 3 | Baseline model development | Completed |
| Progress 4 | Main model implementation | Completed |
| Progress 5 | Core experiments, ablation, and tuning | Completed |
| Progress 6 | Comprehensive evaluation and analysis | Completed |
| Progress 7 | Interactive prototype and final report draft | Completed |

**Current status:** Progress 1–7 completed. The final scientific report and
presentation are being prepared.

## Progress Reports and Results

| Report | Description |
|---|---|
| [Progress 6 — Evaluation and Analysis](reports/progress6/PROGRESS6_REPORT.md) | Full benchmark evaluation, error analysis, visualization, and efficiency results |
| [Progress 7 — Prototype and Demonstration](reports/progress7/PROGRESS7_REPORT.md) | Gradio implementation, validation, and demo results |
| [Single-Image Comparison — All Domains](reports/progress7/single_image_comparison_all_domains.csv) | Comparison of all 12 model-fold combinations |
| [Single-Image Detections — All Domains](reports/progress7/single_image_detections_all_domains.csv) | Individual prediction records from the demo evaluation |

## Research Scope and Notes

This repository focuses on comparative research into cross-domain object
detection for oil palm FFB ripeness.

The full benchmark evaluation in Progress 6 is the primary basis for
quantitative model comparison. The single-image demonstrations in Progress 7
are provided to illustrate application behavior and are not substitutes for
the full test-set evaluation.
