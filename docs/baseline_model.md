
# Baseline Model: RF-DETR vs YOLO pada Deteksi Kematangan TBS Kelapa Sawit

## 1. Tujuan Eksperimen

Eksperimen baseline dilakukan untuk memperoleh performa awal model RF-DETR dan YOLO pada tugas deteksi kematangan Tandan Buah Segar (TBS) kelapa sawit dalam skenario lintas domain.

Eksperimen ini menjadi dasar perbandingan sebelum dilakukan pengembangan atau optimasi model pada tahap penelitian berikutnya.

Model yang dievaluasi:

### RF-DETR
- RF-DETR Nano
- RF-DETR Small
- RF-DETR Medium

### YOLO
- YOLOv8n
- YOLO11n

Total terdapat 15 eksperimen baseline yang terdiri atas lima varian model pada tiga skenario Leave-One-Dataset-Out (LODO).

## 2. Dataset dan Skenario Eksperimen

Penelitian menggunakan tiga dataset dari domain berbeda:

1. Pabrik Kalsel.
2. Perkebunan Kalteng.
3. Malaysia.

Untuk menyamakan label antar-dataset, eksperimen menggunakan dua kelas yang memiliki kesamaan label:

| Class ID | Class Name |
|---|---|
| 0 | Unripe |
| 1 | Ripe |

Label asli yang tidak memiliki padanan konsisten antar-dataset tidak dimasukkan dalam eksperimen klasifikasi bersama ini.

### 2.1 Skenario Leave-One-Dataset-Out

| Skenario | Dataset Training | Dataset Testing |
|---|---|---|
| LODO 1 – Pabrik | Kalteng + Malaysia | Pabrik Kalsel |
| LODO 2 – Kalteng | Pabrik Kalsel + Malaysia | Perkebunan Kalteng |
| LODO 3 – Malaysia | Pabrik Kalsel + Kalteng | Malaysia |

Setiap skenario menggunakan satu dataset sebagai domain pengujian yang tidak digunakan dalam training.

Dengan pendekatan ini, penelitian mengevaluasi kemampuan model mendeteksi objek pada dataset dari domain yang berbeda dengan data training.

## 3. Konfigurasi Model

### 3.1 RF-DETR

Tiga varian RF-DETR digunakan dalam eksperimen baseline.

| Parameter | Nano | Small | Medium |
|---|---:|---:|---:|
| Encoder | DINOv2 Windowed Small | DINOv2 Windowed Small | DINOv2 Windowed Small |
| Decoder layers | 2 | 3 | 4 |
| Input resolution | 384 | 512 | 576 |
| Hidden dimension | 256 | 256 | 256 |
| Number of queries | 300 | 300 | 300 |
| Number of classes | 2 | 2 | 2 |
| AMP | Aktif | Aktif | Aktif |
| Pretrained weights | Ya | Ya | Ya |

### 3.2 YOLO

Model YOLO yang digunakan:

- YOLOv8n
- YOLO11n

Kedua model menggunakan konfigurasi training yang sama pada enam eksperimen LODO.

| Parameter | Nilai |
|---|---:|
| Epoch | 100 |
| Patience | 101 |
| Batch size | 2 |
| Image size | 512 |
| Optimizer | AdamW |
| Initial learning rate | 0.001667 |
| Final learning rate factor | 0.01 |
| Momentum | 0.937 |
| Weight decay | 0.0005 |
| Warmup epochs | 3 |
| Warmup momentum | 0.8 |
| Warmup bias learning rate | 0.1 |
| Random seed | 42 |
| Deterministic | True |
| AMP | True |
| Workers | 0 |
| Pretrained | True |

Pengaturan augmentasi yang tercatat:
- Horizontal flip probability: 0.5.
- Mosaic: 0.
- MixUp: 0.
- Pengaturan augmentasi lainnya mengikuti nilai pada `args.yaml`.

## 4. Hyperparameter Training RF-DETR

Seluruh sembilan eksperimen RF-DETR menggunakan konfigurasi training berikut:

| Parameter | Nilai |
|---|---:|
| Epoch target | 100 |
| Batch size | 2 |
| Gradient accumulation steps | 8 |
| Effective batch size | 16 |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Random seed | 42 |
| Workers | 0 |
| AMP | True |
| Pretrained weights | True |

Effective batch size dihitung dari batch size dikalikan gradient accumulation steps, yaitu 2 × 8 = 16.

### 4.1 Konfigurasi berdasarkan varian

| Varian | Resolution | Decoder layers | Positional encoding size |
|---|---:|---:|---:|
| Nano | 384 | 2 | 24 |
| Small | 512 | 3 | 32 |
| Medium | 576 | 4 | 36 |

## 5. Hasil Training dan Validation

Training baseline ditargetkan selama 100 epoch.

File `metrics.csv` RF-DETR menyediakan informasi training loss, learning rate, dan validation metrics. Sementara itu, file `results.csv` YOLO menyediakan training loss, validation loss, precision, recall, mAP50, dan mAP50-95.

### 5.1 Visualisasi YOLO

Lokasi visualisasi:

`results/visualization/baseline/`

| Skenario | File |
|---|---|
| LODO 1 | `lodo_1_pabrik_loss.png` |
| LODO 1 | `lodo_1_pabrik_metrics.png` |
| LODO 2 | `lodo_2_kalteng_loss.png` |
| LODO 2 | `lodo_2_kalteng_metrics.png` |
| LODO 3 | `lodo_3_malaysia_loss.png` |
| LODO 3 | `lodo_3_malaysia_metrics.png` |

Setiap grafik loss membandingkan training dan validation loss YOLOv8n serta YOLO11n. Grafik metrics membandingkan precision, recall, mAP50, dan mAP50-95.

### 5.2 Visualisasi RF-DETR

Lokasi visualisasi:

`results/visualization/baseline/`

| Skenario | File |
|---|---|
| LODO 1 | `rfdetr_lodo_1_pabrik_loss.png` |
| LODO 1 | `rfdetr_lodo_1_pabrik_metrics.png` |
| LODO 2 | `rfdetr_lodo_2_kalteng_loss.png` |
| LODO 2 | `rfdetr_lodo_2_kalteng_metrics.png` |
| LODO 3 | `rfdetr_lodo_3_malaysia_loss.png` |
| LODO 3 | `rfdetr_lodo_3_malaysia_metrics.png` |

Grafik loss RF-DETR mencakup total loss, bounding box loss, classification loss, dan GIoU loss.

Grafik validation mencakup precision, recall, F1-score, mAP50, dan mAP50-95.

### 5.3 Catatan Kualitas Log Training

Terdapat beberapa anomali pencatatan pada log RF-DETR:

1. RF-DETR Small LODO 3 memiliki beberapa epoch dengan lebih dari satu record training loss. Nilai tersebut dirata-ratakan untuk keperluan visualisasi.
2. RF-DETR Medium LODO 2 tidak memiliki record training loss pada epoch 39. Epoch tersebut ditampilkan sebagai celah pada grafik.
3. Seluruh sembilan eksperimen memiliki 100 epoch validation metrics.
4. Pengolahan visualisasi tidak mengubah file CSV asli.

Rata-rata record loss yang tercatat tidak otomatis dapat dianggap sebagai rata-rata seluruh batch dalam satu epoch.

## 6. Evaluasi Baseline pada Data Testing

Evaluasi dilakukan pada dataset testing untuk setiap skenario LODO.

Konfigurasi evaluasi:

| Parameter | Nilai |
|---|---:|
| Confidence threshold evaluasi | 0.25 |
| IoU threshold | 0.5 |
| YOLO inference image size | 512 |
| Jumlah kelas | 2 |

Untuk evaluasi COCO, mAP dihitung melalui prosedur evaluasi COCO. Sementara itu, precision, recall, dan F1-score dihitung menggunakan threshold confidence dan IoU yang telah ditentukan.

### 6.1 Hasil LODO 1 – Pabrik Kalsel

| Model | Precision | Recall | F1-score | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| RF-DETR Nano | 49.34% | 48.40% | 44.22% | 44.10% | 35.15% |
| RF-DETR Small | 44.39% | 42.10% | 41.47% | 37.67% | 28.72% |
| RF-DETR Medium | 52.38% | 58.39% | 47.31% | 45.74% | 37.00% |
| YOLOv8n | 20.42% | 6.68% | 10.07% | 12.48% | 4.76% |
| YOLO11n | 18.84% | 10.16% | 13.01% | 10.87% | 4.51% |

Model dengan mAP50-95 tertinggi pada LODO 1 adalah RF-DETR Medium sebesar 37.00%.

### 6.2 Hasil LODO 2 – Perkebunan Kalteng

| Model | Precision | Recall | F1-score | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| RF-DETR Nano | 85.84% | 58.57% | 67.96% | 64.14% | 43.22% |
| RF-DETR Small | 83.61% | 57.00% | 67.01% | 67.16% | 45.34% |
| RF-DETR Medium | 81.73% | 57.02% | 65.88% | 63.11% | 43.24% |
| YOLOv8n | 68.12% | 21.49% | 31.06% | 25.30% | 10.76% |
| YOLO11n | 61.76% | 14.26% | 23.14% | 23.87% | 10.17% |

Model dengan mAP50-95 tertinggi pada LODO 2 adalah RF-DETR Small sebesar 45.34%.

### 6.3 Hasil LODO 3 – Malaysia

| Model | Precision | Recall | F1-score | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| RF-DETR Nano | 51.75% | 90.00% | 65.72% | 86.07% | 72.06% |
| RF-DETR Small | 49.99% | 93.33% | 65.02% | 84.15% | 70.63% |
| RF-DETR Medium | 56.99% | 91.54% | 69.57% | 87.24% | 73.91% |
| YOLOv8n | 74.91% | 87.44% | 80.62% | 85.46% | 59.21% |
| YOLO11n | 65.91% | 78.59% | 71.17% | 76.61% | 56.27% |

Model dengan mAP50-95 tertinggi pada LODO 3 adalah RF-DETR Medium sebesar 73.91%.

YOLOv8n memperoleh F1-score tertinggi pada skenario ini, yaitu 80.62%.

## 7. Ringkasan Perbandingan Baseline

### 7.1 Model Terbaik Berdasarkan mAP50-95

| Skenario | Model Terbaik | mAP50-95 |
|---|---|---:|
| LODO 1 – Pabrik | RF-DETR Medium | 37.00% |
| LODO 2 – Kalteng | RF-DETR Small | 45.34% |
| LODO 3 – Malaysia | RF-DETR Medium | 73.91% |

Berdasarkan hasil pengujian, RF-DETR memperoleh mAP50-95 lebih tinggi dibandingkan kedua model YOLO pada ketiga skenario LODO.

Namun, pada LODO 3, YOLOv8n memperoleh F1-score lebih tinggi dibandingkan seluruh varian RF-DETR.

### 7.2 Interpretasi Hasil

Beberapa temuan dari eksperimen baseline:

1. RF-DETR menunjukkan performa mAP50-95 lebih tinggi daripada YOLO pada seluruh skenario pengujian.
2. RF-DETR Medium menjadi model dengan mAP50-95 tertinggi pada LODO 1 dan LODO 3.
3. RF-DETR Small menghasilkan mAP50-95 tertinggi pada LODO 2.
4. YOLOv8n menghasilkan F1-score tertinggi pada LODO 3.
5. Performa model berbeda antar-skenario. Hal ini menunjukkan bahwa hasil deteksi dipengaruhi oleh karakteristik dataset pengujian dan perbedaan domain.

Perbandingan antar-skenario tidak dapat langsung dianggap sebagai ukuran penurunan generalisasi karena setiap skenario menggunakan domain pengujian yang berbeda.

## 8. Kesimpulan Baseline

Eksperimen baseline telah mencakup lima varian model pada tiga skenario LODO, sehingga menghasilkan 15 eksperimen.

Hasil pengujian menunjukkan bahwa RF-DETR memiliki keunggulan pada mAP50-95 dalam ketiga skenario. Sementara itu, YOLOv8n menunjukkan performa F1-score yang kompetitif pada pengujian domain Malaysia.

Hasil baseline ini digunakan sebagai titik awal untuk penelitian lanjutan, khususnya dalam analisis kemampuan generalisasi lintas domain, optimasi model, dan pengembangan model deteksi yang lebih efisien.

## 9. Catatan dan Keterbatasan

1. Eksperimen menggunakan dua kelas bersama, yaitu Unripe dan Ripe, bukan seluruh kelas asli pada setiap dataset.
2. Jumlah objek dan karakteristik data pengujian berbeda antar-skenario.
3. Hasil validation selama training dibedakan dari hasil evaluasi test.
4. Terdapat anomali pencatatan training loss pada dua eksperimen RF-DETR yang telah didokumentasikan.
5. Hasil baseline belum mencakup optimasi model, pruning, quantization, atau pengukuran latency pada perangkat mobile.
6. Hasil ini merupakan baseline awal dan tidak boleh dianggap sebagai hasil akhir seluruh penelitian.

## 10. Lokasi Artefak Eksperimen

| Artefak | Lokasi |
|---|---|
| YOLO baseline checkpoints | `runs/baseline_v1/yolov8n/` dan `runs/baseline_v1/yolo11n/` |
| RF-DETR baseline checkpoints | `runs/baseline_v1/rfdetr/` |
| YOLO training logs | `runs/baseline_v1/` pada direktori masing-masing eksperimen |
| RF-DETR training logs | `runs/baseline_v1/rfdetr/` pada direktori masing-masing eksperimen |
| Baseline evaluation | `results/evaluation/` |
| Diagnostic evaluation | `results/evaluation/diagnostic/` |
| Baseline visualizations | `results/visualization/baseline/` |
