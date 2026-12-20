# Progress 6 — Evaluation and Analysis

## 1. Tujuan

Progress 6 mengevaluasi dan menganalisis checkpoint model yang telah dilatih pada tahap sebelumnya. Kegiatan mencakup evaluasi deteksi pada tiga domain pengujian LODO, analisis per kelas, confusion matrix, error analysis, visualisasi internal model, serta pengukuran efisiensi komputasi.

Tahap ini merupakan evaluasi checkpoint yang sudah tersedia, bukan pelatihan ulang model.

## 2. Dataset dan pembagian pengujian

Pengujian menggunakan tiga held-out domain. Kelas objek mengikuti urutan **0 = Unripe** dan **1 = Ripe**.

| Domain | Jumlah gambar | Jumlah objek anotasi |
| --- | --- | --- |
| Pabrik | 79 | 270 |
| Kalteng | 278 | 503 |
| Malaysia | 69 | 69 |
| Total | 426 | 842 |

Secara keseluruhan, pengujian mencakup **426 gambar dan 842 objek anotasi**. Jumlah gambar dan objek berbeda antar-domain; karena itu, hasil macro pada laporan ini memberikan bobot yang sama kepada setiap fold, bukan bobot berdasarkan jumlah gambar atau objek.

## 3. Model yang dibandingkan

Empat konfigurasi checkpoint dievaluasi:

- **RF-DETR Small Baseline** — checkpoint baseline RF-DETR Small.
- **RF-DETR Progress 5 A1** — checkpoint RF-DETR hasil konfigurasi A1 pada Progress 5.
- **YOLO11n** — model pembanding YOLO11 nano.
- **YOLOv8n** — model pembanding YOLOv8 nano.

Setiap model dievaluasi pada ketiga fold LODO. Total terdapat **12 kombinasi model-fold**.

## 4. Konfigurasi evaluasi deteksi

Konfigurasi evaluasi yang digunakan:

| Pengaturan | Nilai |
|---|---:|
| Resolusi input | 512 × 512 |
| Confidence floor untuk evaluasi COCO mAP | 0.001 |
| Confidence threshold untuk P/R/F1 tetap | 0.25 |
| IoU threshold pencocokan P/R/F1 | 0.50 |
| YOLO NMS IoU | 0.70 |
| Maksimum deteksi per gambar | 300 |
| Kelas | Unripe dan Ripe |

COCO mAP dihitung menggunakan confidence floor 0.001. Precision, Recall, dan F1 pada tabel fixed-threshold dihitung pada confidence 0.25 dengan IoU pencocokan 0.50. Nilai tersebut merupakan dua bentuk evaluasi yang berbeda dan tidak boleh dianggap menggunakan threshold yang sama.

## 5. Hasil performa macro

Tabel berikut menampilkan rata-rata macro tiga fold beserta standar deviasi antar-fold. Nilai disajikan dalam persen.

| Model | mAP50 | mAP75 | mAP50–95 | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Progress 5 A1 | 62.63 ± 17.18% | 54.09 ± 19.75% | 48.43 ± 17.64% | 60.66 ± 14.61% | 65.61 ± 19.05% | 59.45 ± 8.82% |
| RF-DETR Small Baseline | 62.99 ± 19.20% | 55.07 ± 19.50% | 48.23 ± 17.23% | 59.33 ± 17.32% | 64.14 ± 21.52% | 57.83 ± 11.60% |
| YOLO11n | 36.65 ± 29.22% | 25.96 ± 28.94% | 23.62 ± 23.37% | 46.59 ± 20.69% | 34.49 ± 31.22% | 35.50 ± 25.14% |
| YOLOv8n | 39.63 ± 31.58% | 26.65 ± 29.64% | 24.88 ± 24.49% | 50.13 ± 22.16% | 38.53 ± 35.10% | 38.75 ± 27.56% |

### Interpretasi

- **RF-DETR Small Baseline** menghasilkan macro mAP50 tertinggi, yaitu 62.99%.
- **RF-DETR Progress 5 A1** menghasilkan macro mAP50–95 tertinggi, yaitu 48.43%.
- **RF-DETR Progress 5 A1** menghasilkan macro F1 tertinggi, yaitu 59.45%.

Dibandingkan RF-DETR Small Baseline, RF-DETR Progress 5 A1 memiliki selisih macro F1 sebesar **+1.62 percentage points**, selisih mAP50–95 sebesar **+0.20 percentage points**, dan selisih mAP50 sebesar **-0.36 percentage points**. Perbedaan ini bersifat deskriptif. Tidak dilakukan uji signifikansi statistik, sehingga perbedaan tersebut tidak dinyatakan signifikan.

Standar deviasi antar-fold menunjukkan adanya variasi performa berdasarkan domain. Karena hanya terdapat tiga fold/domain, nilai macro perlu dibaca bersama hasil per-domain.

## 6. Hasil per fold

| Model | Domain | Gambar | GT | mAP50 | mAP75 | mAP50–95 | Precision | Recall | F1 | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Progress 5 A1 | Pabrik | 79 | 270 | 42.29% | 36.32% | 31.69% | 48.22% | 50.08% | 47.08% | 140 | 119 | 130 |
| RF-DETR Progress 5 A1 | Kalteng | 278 | 503 | 61.28% | 44.31% | 40.78% | 81.17% | 54.31% | 64.33% | 241 | 61 | 262 |
| RF-DETR Progress 5 A1 | Malaysia | 69 | 69 | 84.31% | 81.64% | 72.81% | 52.59% | 92.44% | 66.96% | 64 | 57 | 5 |
| RF-DETR Small Baseline | Pabrik | 79 | 270 | 37.67% | 32.96% | 28.72% | 44.39% | 42.10% | 41.47% | 127 | 123 | 143 |
| RF-DETR Small Baseline | Kalteng | 278 | 503 | 67.16% | 51.84% | 45.34% | 83.61% | 57.00% | 67.01% | 256 | 54 | 247 |
| RF-DETR Small Baseline | Malaysia | 69 | 69 | 84.15% | 80.40% | 70.63% | 49.99% | 93.33% | 65.02% | 65 | 64 | 4 |
| YOLO11n | Pabrik | 79 | 270 | 9.52% | 3.84% | 4.09% | 17.64% | 10.62% | 13.06% | 43 | 168 | 227 |
| YOLO11n | Kalteng | 278 | 503 | 23.22% | 7.20% | 10.29% | 57.34% | 14.26% | 22.83% | 69 | 59 | 434 |
| YOLO11n | Malaysia | 69 | 69 | 77.20% | 66.85% | 56.48% | 64.78% | 78.59% | 70.60% | 55 | 31 | 14 |
| YOLOv8n | Pabrik | 79 | 270 | 11.11% | 3.48% | 4.58% | 18.83% | 6.68% | 9.86% | 29 | 153 | 241 |
| YOLOv8n | Kalteng | 278 | 503 | 24.14% | 7.99% | 10.74% | 64.57% | 21.49% | 30.54% | 85 | 45 | 418 |
| YOLOv8n | Malaysia | 69 | 69 | 83.65% | 68.49% | 59.33% | 67.00% | 87.44% | 75.86% | 61 | 29 | 8 |

### Model dengan F1 tertinggi pada setiap domain

- **Pabrik:** RF-DETR Progress 5 A1, F1 47.08%.
- **Kalteng:** RF-DETR Small Baseline, F1 67.01%.
- **Malaysia:** YOLOv8n, F1 75.86%.

### Interpretasi lintas domain

Hasil menunjukkan bahwa performa model tidak seragam di seluruh domain. RF-DETR memberikan hasil yang lebih kuat pada domain Pabrik dan Kalteng secara umum. Sebaliknya, YOLOv8n memperoleh F1 yang lebih tinggi pada domain Malaysia dibandingkan model lainnya.

Temuan ini menunjukkan pentingnya evaluasi lintas domain: kesimpulan berdasarkan satu fold saja belum cukup untuk menggambarkan kemampuan generalisasi model pada seluruh kondisi pengujian.

## 7. Analisis per kelas

Precision, Recall, dan F1 pada tabel ini menggunakan threshold tetap yang sama dengan evaluasi fixed-threshold, yaitu confidence 0.25 dan IoU 0.50.

| Model | Domain | Kelas | mAP50 | mAP50–95 | Precision | Recall | F1 | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Progress 5 A1 | Pabrik | Ripe | 23.48% | 18.27% | 26.32% | 47.17% | 33.78% | 25 | 70 | 28 |
| RF-DETR Progress 5 A1 | Pabrik | Unripe | 61.11% | 45.10% | 70.12% | 53.00% | 60.37% | 115 | 49 | 102 |
| RF-DETR Progress 5 A1 | Kalteng | Ripe | 80.48% | 58.15% | 89.76% | 71.70% | 79.72% | 114 | 13 | 45 |
| RF-DETR Progress 5 A1 | Kalteng | Unripe | 42.07% | 23.42% | 72.57% | 36.92% | 48.94% | 127 | 48 | 217 |
| RF-DETR Progress 5 A1 | Malaysia | Ripe | 90.27% | 77.95% | 57.81% | 94.87% | 71.84% | 37 | 27 | 2 |
| RF-DETR Progress 5 A1 | Malaysia | Unripe | 78.36% | 67.66% | 47.37% | 90.00% | 62.07% | 27 | 30 | 3 |
| RF-DETR Small Baseline | Pabrik | Ripe | 16.55% | 12.70% | 19.35% | 33.96% | 24.66% | 18 | 75 | 35 |
| RF-DETR Small Baseline | Pabrik | Unripe | 58.79% | 44.73% | 69.43% | 50.23% | 58.29% | 109 | 48 | 108 |
| RF-DETR Small Baseline | Kalteng | Ripe | 82.28% | 59.24% | 90.00% | 73.58% | 80.97% | 117 | 13 | 42 |
| RF-DETR Small Baseline | Kalteng | Unripe | 52.03% | 31.44% | 77.22% | 40.41% | 53.05% | 139 | 41 | 205 |
| RF-DETR Small Baseline | Malaysia | Ripe | 94.25% | 78.29% | 57.35% | 100.00% | 72.90% | 39 | 29 | 0 |
| RF-DETR Small Baseline | Malaysia | Unripe | 74.04% | 62.96% | 42.62% | 86.67% | 57.14% | 26 | 35 | 4 |
| YOLO11n | Pabrik | Ripe | 1.10% | 0.28% | 1.14% | 1.89% | 1.42% | 1 | 87 | 52 |
| YOLO11n | Pabrik | Unripe | 17.94% | 7.91% | 34.15% | 19.35% | 24.71% | 42 | 81 | 175 |
| YOLO11n | Kalteng | Ripe | 25.80% | 11.91% | 65.79% | 15.72% | 25.38% | 25 | 13 | 134 |
| YOLO11n | Kalteng | Unripe | 20.65% | 8.66% | 48.89% | 12.79% | 20.28% | 44 | 46 | 300 |
| YOLO11n | Malaysia | Ripe | 88.12% | 67.38% | 61.82% | 87.18% | 72.34% | 34 | 21 | 5 |
| YOLO11n | Malaysia | Unripe | 66.28% | 45.58% | 67.74% | 70.00% | 68.85% | 21 | 10 | 9 |
| YOLOv8n | Pabrik | Ripe | 0.85% | 0.48% | 0.00% | 0.00% | 0.00% | 0 | 105 | 53 |
| YOLOv8n | Pabrik | Unripe | 21.37% | 8.68% | 37.66% | 13.36% | 19.73% | 29 | 48 | 188 |
| YOLOv8n | Kalteng | Ripe | 35.41% | 16.22% | 68.35% | 33.96% | 45.38% | 54 | 25 | 105 |
| YOLOv8n | Kalteng | Unripe | 12.87% | 5.26% | 60.78% | 9.01% | 15.70% | 31 | 20 | 313 |
| YOLOv8n | Malaysia | Ripe | 92.03% | 71.46% | 74.00% | 94.87% | 83.15% | 37 | 13 | 2 |
| YOLOv8n | Malaysia | Unripe | 75.27% | 47.19% | 60.00% | 80.00% | 68.57% | 24 | 16 | 6 |

Tabel per kelas membantu mengidentifikasi perbedaan kesulitan deteksi antara kelas Unripe dan Ripe. Hasilnya perlu dibaca per domain karena distribusi objek pada setiap fold tidak sama.

File [per_class_metrics_all.csv](tables/per_class_metrics_all.csv) menyediakan seluruh metrik per kelas, sedangkan [error_cases_all.csv](tables/error_cases_all.csv) menyediakan rincian kasus kesalahan yang dikumpulkan dari evaluasi.

## 8. Confusion matrix dan error analysis

Confusion matrix tersedia dalam bentuk hitungan dan normalized untuk setiap kombinasi model-fold. Total gambar yang disalin dan diverifikasi adalah **24/24 file**.

| Model | Domain | Confusion matrix | Normalized |
| --- | --- | --- | --- |
| RF-DETR Progress 5 A1 | Pabrik | [Raw](figures/confusion_matrices/rfdetr_progress5_a1_lodo_1_pabrik_confusion_matrix.png) | [Normalized](figures/confusion_matrices/rfdetr_progress5_a1_lodo_1_pabrik_confusion_matrix_normalized.png) |
| RF-DETR Progress 5 A1 | Kalteng | [Raw](figures/confusion_matrices/rfdetr_progress5_a1_lodo_2_kalteng_confusion_matrix.png) | [Normalized](figures/confusion_matrices/rfdetr_progress5_a1_lodo_2_kalteng_confusion_matrix_normalized.png) |
| RF-DETR Progress 5 A1 | Malaysia | [Raw](figures/confusion_matrices/rfdetr_progress5_a1_lodo_3_malaysia_confusion_matrix.png) | [Normalized](figures/confusion_matrices/rfdetr_progress5_a1_lodo_3_malaysia_confusion_matrix_normalized.png) |
| RF-DETR Small Baseline | Pabrik | [Raw](figures/confusion_matrices/rfdetr_small_baseline_lodo_1_pabrik_confusion_matrix.png) | [Normalized](figures/confusion_matrices/rfdetr_small_baseline_lodo_1_pabrik_confusion_matrix_normalized.png) |
| RF-DETR Small Baseline | Kalteng | [Raw](figures/confusion_matrices/rfdetr_small_baseline_lodo_2_kalteng_confusion_matrix.png) | [Normalized](figures/confusion_matrices/rfdetr_small_baseline_lodo_2_kalteng_confusion_matrix_normalized.png) |
| RF-DETR Small Baseline | Malaysia | [Raw](figures/confusion_matrices/rfdetr_small_baseline_lodo_3_malaysia_confusion_matrix.png) | [Normalized](figures/confusion_matrices/rfdetr_small_baseline_lodo_3_malaysia_confusion_matrix_normalized.png) |
| YOLO11n | Pabrik | [Raw](figures/confusion_matrices/yolo11n_lodo_1_pabrik_confusion_matrix.png) | [Normalized](figures/confusion_matrices/yolo11n_lodo_1_pabrik_confusion_matrix_normalized.png) |
| YOLO11n | Kalteng | [Raw](figures/confusion_matrices/yolo11n_lodo_2_kalteng_confusion_matrix.png) | [Normalized](figures/confusion_matrices/yolo11n_lodo_2_kalteng_confusion_matrix_normalized.png) |
| YOLO11n | Malaysia | [Raw](figures/confusion_matrices/yolo11n_lodo_3_malaysia_confusion_matrix.png) | [Normalized](figures/confusion_matrices/yolo11n_lodo_3_malaysia_confusion_matrix_normalized.png) |
| YOLOv8n | Pabrik | [Raw](figures/confusion_matrices/yolov8n_lodo_1_pabrik_confusion_matrix.png) | [Normalized](figures/confusion_matrices/yolov8n_lodo_1_pabrik_confusion_matrix_normalized.png) |
| YOLOv8n | Kalteng | [Raw](figures/confusion_matrices/yolov8n_lodo_2_kalteng_confusion_matrix.png) | [Normalized](figures/confusion_matrices/yolov8n_lodo_2_kalteng_confusion_matrix_normalized.png) |
| YOLOv8n | Malaysia | [Raw](figures/confusion_matrices/yolov8n_lodo_3_malaysia_confusion_matrix.png) | [Normalized](figures/confusion_matrices/yolov8n_lodo_3_malaysia_confusion_matrix_normalized.png) |

Confusion matrix menggunakan pencocokan class-aware terlebih dahulu, kemudian pencocokan residual lintas kelas untuk mengidentifikasi indikasi kesalahan klasifikasi. Ground truth yang tidak memiliki pasangan menjadi false negative, sedangkan prediksi yang tidak memiliki pasangan menjadi false positive. Pemeriksaan konsistensi memastikan diagonal true positive sesuai dengan true positive pada evaluator fixed-threshold.

Error analysis digunakan untuk memisahkan kasus false positive, false negative, dan prediksi dengan kelas yang tidak sesuai. Interpretasi kesalahan perlu mempertimbangkan karakteristik citra pada masing-masing domain.

## 9. Analisis visualisasi kualitatif

### 9.1 Ground truth dan prediksi

![Ground truth versus predictions](figures/contact_predictions.png)

Contact sheet menampilkan contoh ground truth dan prediksi dari empat model pada tiga domain. Sampel dipilih sebagai representative hard cases berdasarkan jumlah error, sehingga gambar tersebut digunakan untuk analisis kualitatif dan bukan sebagai sampel acak yang mewakili seluruh test set.

### 9.2 Respons fitur internal

![Internal feature visualization](figures/contact_internal_features.png)

Visualisasi internal RF-DETR merupakan agregasi deformable cross-attention sampling map dari decoder. Visualisasi YOLO merupakan feature activation map dari layer intermediate. Keduanya mempunyai mekanisme dan skala yang berbeda, sehingga intensitas warna tidak dibandingkan secara langsung sebagai ukuran kuantitatif tingkat perhatian model.

Visualisasi ini bukan Grad-CAM.

### 9.3 Audit gambar sumber

![Source image audit](figures/source_images_audit.png)

Pada dua sampel gambar Pabrik yang diperiksa secara khusus, terdapat area near-black pada baris 0–87 dan 328–415 dari gambar berukuran 416 × 416 piksel. Area tersebut sudah terdapat pada gambar sumber dataset dan bukan hasil penggambaran bounding box oleh visualizer. Temuan ini hanya merujuk pada dua sampel yang diaudit, bukan seluruh citra Pabrik.

Audit koordinat pada 12 sampel visualisasi tidak menemukan bounding box ground truth maupun prediksi yang berada di luar batas gambar. Seluruh 24 gambar confusion matrix yang disalin juga lolos pemeriksaan kesamaan file dan validitas gambar.

## 10. Analisis efisiensi komputasi

Benchmark efisiensi dilakukan menggunakan FP32, batch size 1, resolusi 512, pada GPU NVIDIA H200 MIG. Setiap pengujian menggunakan 50 warm-up dan 200 pengukuran. Latency yang dilaporkan merupakan waktu end-to-end pada pipeline benchmark, yang mencakup pembacaan gambar, preprocessing, inference, dan post-processing.

| Model | Checkpoint (MB) | Parameter (M) | Estimasi GFLOPs* | Mean latency (ms) | P95 (ms) | Throughput (FPS) | GPU peak increment (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR Progress 5 A1 | 121.60 | 31.795 | 59.620 | 14.717 | 16.647 | 68.63 | 40.70 |
| RF-DETR Small Baseline | 121.60 | 31.795 | 59.620 | 14.971 | 15.893 | 67.28 | 40.70 |
| YOLO11n | 5.24 | 2.605 | 4.190 | 5.520 | 5.809 | 181.76 | 13.76 |
| YOLOv8n | 6.19 | 3.138 | 5.600 | 4.873 | 5.169 | 205.89 | 13.26 |

YOLOv8n mencatat mean latency terendah dan throughput tertinggi pada lingkungan server benchmark. RF-DETR memiliki jumlah parameter dan ukuran checkpoint yang lebih besar pada konfigurasi yang diuji.

\* **Estimasi GFLOPs** berasal dari profil THOP dengan pendekatan 2 × MACs. Nilai ini merupakan estimasi kompleksitas, bukan pengukuran FLOPs definitif. Profil RF-DETR Small digunakan untuk kedua varian RF-DETR karena keduanya menggunakan arsitektur Small. Kolom GFLOPs pada tabel efisiensi macro asli kosong; angka di atas diambil dari file profil kompleksitas terpisah.

Pengukuran ini dilakukan pada H200 MIG. Hasil latency, throughput, dan penggunaan memori GPU tidak dapat langsung digunakan untuk menyatakan performa pada perangkat mobile, CPU edge, atau perangkat dengan akselerator berbeda.

## 11. Ringkasan temuan

1. RF-DETR Progress 5 A1 memperoleh macro F1 tertinggi, sedangkan RF-DETR Small Baseline memperoleh macro mAP50 tertinggi.
2. RF-DETR Progress 5 A1 memiliki macro mAP50–95 tertinggi, tetapi selisihnya terhadap baseline kecil.
3. Performa model bervariasi antar-domain. YOLOv8n menunjukkan hasil kuat pada Malaysia, sedangkan performa YOLO pada Pabrik dan Kalteng lebih rendah.
4. YOLOv8n menjadi model tercepat pada benchmark H200 MIG, tetapi hasil ini tidak merepresentasikan kecepatan pada perangkat mobile.
5. Visualisasi internal memperlihatkan respons fitur pada sampel yang dianalisis, namun metode visualisasi RF-DETR dan YOLO berbeda dan tidak dibandingkan secara kuantitatif.
6. Hasil evaluasi, confusion matrix, dan koordinat bounding box pada sampel audit telah melalui pemeriksaan integritas.

## 12. Keterbatasan

- Evaluasi lintas domain hanya mencakup tiga fold/domain dengan jumlah gambar dan objek yang tidak seimbang.
- Macro score memberikan bobot sama kepada setiap fold; hasilnya berbeda dari agregasi seluruh prediksi atau micro-average.
- Tidak dilakukan uji signifikansi statistik.
- Sampel visualisasi merupakan representative hard cases, bukan sampel acak seluruh test set.
- Attention map RF-DETR dan feature activation map YOLO bukan metode interpretabilitas yang identik.
- Estimasi GFLOPs menggunakan pendekatan THOP 2 × MACs dan dapat memiliki keterbatasan pada operasi khusus model.
- Benchmark efisiensi dilakukan pada H200 MIG, bukan perangkat target deployment.
- Hasil pada dua gambar Pabrik yang memiliki area near-black tidak dapat digeneralisasi ke semua gambar domain tersebut.

## 13. Kesimpulan

Progress 6 telah menyelesaikan evaluasi kuantitatif dan kualitatif terhadap empat konfigurasi model pada tiga held-out domain. Hasil menunjukkan bahwa RF-DETR memberikan performa macro yang lebih kuat secara keseluruhan, sedangkan keunggulan pada domain tertentu tetap bergantung pada model dan karakteristik domain. Dari sisi efisiensi server, YOLOv8n memiliki latency terendah. Pemilihan model akhir perlu mempertimbangkan keseimbangan antara kualitas deteksi lintas domain, kompleksitas model, dan kebutuhan perangkat deployment.

---

## Referensi artefak

- [Macro performance](tables/macro_summary.csv)
- [Per-fold metrics](tables/per_fold_metrics.csv)
- [Per-class metrics](tables/per_class_metrics_all.csv)
- [Error cases](tables/error_cases_all.csv)
- [Efficiency macro summary](tables/efficiency_macro_summary.csv)
- [Per-model-fold efficiency](tables/per_model_fold_efficiency.csv)
- [Complexity profile](tables/complexity_profile.csv)
