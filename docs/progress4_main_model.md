# Progress 4 — Implementasi dan Training Main Model

## 1. Tujuan

Progress 4 berfokus pada implementasi dan training model utama untuk deteksi kematangan Tandan Buah Segar (TBS) kelapa sawit dalam skenario lintas domain.

RF-DETR ditetapkan sebagai keluarga model utama, sedangkan YOLOv8n dan YOLO11n digunakan sebagai model baseline pembanding.

Eksperimen menggunakan pembagian dataset dan skenario Leave-One-Dataset-Out (LODO) yang sama dengan eksperimen baseline.

## 2. Dataset dan Skenario LODO

Penelitian menggunakan dua kelas bersama:

- Class 0: Unripe
- Class 1: Ripe

| Skenario | Dataset Training | Dataset Testing |
|---|---|---|
| LODO 1 – Pabrik | Kalteng + Malaysia | Pabrik Kalsel |
| LODO 2 – Kalteng | Pabrik Kalsel + Malaysia | Perkebunan Kalteng |
| LODO 3 – Malaysia | Pabrik Kalsel + Kalteng | Malaysia |

Dataset testing pada setiap skenario merupakan domain yang tidak digunakan dalam training.

## 3. Arsitektur Model Utama

Model utama yang digunakan adalah RF-DETR dengan tiga varian:

| Komponen | Nano | Small | Medium |
|---|---:|---:|---:|
| Encoder | DINOv2 Windowed Small | DINOv2 Windowed Small | DINOv2 Windowed Small |
| Decoder layers | 2 | 3 | 4 |
| Input resolution | 384 | 512 | 576 |
| Hidden dimension | 256 | 256 | 256 |
| Number of queries | 300 | 300 | 300 |
| Number of classes | 2 | 2 | 2 |

### 3.1 Konfigurasi RF-DETR Small

| Parameter | Nilai |
|---|---:|
| Model | RFDETRSmall |
| Encoder | DINOv2 Windowed Small |
| Decoder layers | 3 |
| Hidden dimension | 256 |
| Number of queries | 300 |
| Number of selected predictions | 300 |
| Input resolution | 512 × 512 |
| Patch size | 16 |
| Self-attention heads | 8 |
| Cross-attention heads | 16 |
| Feed-forward dimension | 2048 |
| Number of classes | 2 |
| Pretrained weights | RF-DETR Small pretrained |
| AMP | Aktif |
