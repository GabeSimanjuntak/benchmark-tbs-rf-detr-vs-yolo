# Progress 7 — Prototype and Demonstration Report

## 1. Tujuan

Progress 7 menghasilkan prototipe interaktif untuk mendemonstrasikan deteksi kematangan tandan buah segar (TBS) kelapa sawit menggunakan empat checkpoint hasil eksperimen RF-DETR dan YOLO.

Prototipe dibuat menggunakan Gradio dan memanfaatkan checkpoint yang sudah dilatih serta dievaluasi pada Progress 3–6. Tidak dilakukan pelatihan ulang pada tahap demonstrasi ini.

Tujuan demo adalah memperlihatkan cara model melakukan prediksi pada gambar TBS, menampilkan bounding box, kelas, confidence, serta memberikan demonstrasi perbandingan perilaku model pada tiga domain.

## 2. Teknologi dan implementasi

| Komponen | Teknologi |
|---|---|
| Antarmuka demo | Gradio 6.34.0 |
| Bahasa pemrograman | Python |
| Deep learning | PyTorch |
| Object detection | RF-DETR 1.12.1 dan Ultralytics 8.4.215 |
| Visualisasi | Pillow |
| Akselerasi eksperimen | CUDA 12.6 |
| Perangkat pengujian | NVIDIA H200 MIG 1g.18gb |

Demo menggunakan mekanisme single-model cache sehingga satu checkpoint dimuat pada satu waktu. Ketika pengguna mengganti model atau fold, checkpoint sebelumnya dilepaskan sebelum checkpoint baru dimuat.

Untuk RF-DETR, aplikasi menggunakan optimized inference predictor melalui \`native.inference(compile=False, dtype=torch.float32)\`. YOLO menggunakan API prediksi Ultralytics.

## 3. Fitur prototipe

Fitur yang telah diimplementasikan:

1. Upload gambar asli melalui komponen file tanpa mengubah file yang menjadi input inferensi.
2. Preview gambar untuk memastikan objek yang akan diuji.
3. Pemilihan empat konfigurasi model.
4. Pemilihan tiga fold/domain LODO.
5. Inferensi menggunakan checkpoint sesuai model dan fold.
6. Visualisasi bounding box berwarna berdasarkan kelas.
7. Informasi nama kelas dan confidence setiap prediksi.
8. Ringkasan jumlah deteksi Unripe dan Ripe.
9. Waktu pemanggilan inferensi model.
10. Tabel hasil prediksi beserta koordinat bounding box.

Kelas yang digunakan adalah:
- Class 0: Unripe.
- Class 1: Ripe.

## 4. Model yang tersedia

| Model | Identitas eksperimen |
|---|---|
| RF-DETR Small (Baseline) | Baseline RF-DETR Small |
| RF-DETR Small (No Horizontal Flip) | Varian A1 tanpa horizontal flip |
| YOLO11 Nano | Baseline YOLO11n |
| YOLOv8 Nano | Baseline YOLOv8n |

Setiap model mempunyai checkpoint tersendiri pada masing-masing fold. Pemilihan domain di aplikasi menentukan checkpoint fold yang digunakan.

Nama domain pada aplikasi mengacu kepada fold pengujian LODO. Pilihan domain tidak berarti checkpoint tersebut dilatih menggunakan seluruh gambar dari domain yang sedang dipilih.

## 5. Sampel dan konfigurasi demonstrasi

Demonstrasi menggunakan satu gambar test terpilih dari setiap domain.

| Domain | Nama gambar | GT total | GT Unripe | GT Ripe |
| --- | --- | --- | --- | --- |
| Pabrik | pabrik_demo_test.jpg | 2 | 2 | 0 |
| Kalteng | kalteng_demo_test.jpg | 1 | 1 | 0 |
| Malaysia | malaysia_demo_test.jpg | 1 | 0 | 1 |

Ketiga gambar diverifikasi dengan pencocokan SHA-256 terhadap file sumber dataset sebelum label Ground Truth digunakan.

Konfigurasi pencocokan hasil prediksi:

| Pengaturan | Nilai |
|---|---:|
| Confidence threshold | 0.25 |
| IoU threshold pencocokan | 0.50 |
| Matching | Class-aware, one-to-one |
| Evaluasi | TP, FP, FN, Precision, Recall, F1 |
| Jumlah model | 4 |
| Jumlah domain | 3 |
| Total kombinasi model-domain | 12 |

Prediksi dipasangkan dengan Ground Truth secara satu-ke-satu. Prediksi tanpa pasangan yang memenuhi kelas dan IoU minimum dihitung sebagai false positive, sedangkan anotasi tanpa pasangan yang benar dihitung sebagai false negative.

Prediksi yang overlap dengan objek tetapi memiliki kelas berbeda juga dicatat sebagai indikasi class mismatch. Kategori diagnostik tersebut tidak dihitung sebagai true positive.

## 6. Hasil demonstrasi lintas domain

Pada tabel berikut, pasangan jumlah prediksi ditulis sebagai Unripe/Ripe. Nilai metrik merupakan hasil pencocokan pada satu gambar untuk masing-masing domain, bukan rata-rata dataset.

| Domain | Model | GT U/R | Pred U/R | TP | FP | FN | Precision | Recall | F1 | Class mismatch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pabrik | RF-DETR Small (Baseline) | 2/0 | 2/0 | 2 | 0 | 0 | 100.00% | 100.00% | 100.00% | 0 |
| Pabrik | RF-DETR Small (No Horizontal Flip) | 2/0 | 2/1 | 2 | 1 | 0 | 66.67% | 100.00% | 80.00% | 0 |
| Pabrik | YOLO11 Nano | 2/0 | 2/1 | 1 | 2 | 1 | 33.33% | 50.00% | 40.00% | 1 |
| Pabrik | YOLOv8 Nano | 2/0 | 1/2 | 1 | 2 | 1 | 33.33% | 50.00% | 40.00% | 1 |
| Kalteng | RF-DETR Small (Baseline) | 1/0 | 1/0 | 1 | 0 | 0 | 100.00% | 100.00% | 100.00% | 0 |
| Kalteng | RF-DETR Small (No Horizontal Flip) | 1/0 | 0/0 | 0 | 0 | 1 | 0.00% | 0.00% | 0.00% | 0 |
| Kalteng | YOLO11 Nano | 1/0 | 1/0 | 0 | 1 | 1 | 0.00% | 0.00% | 0.00% | 0 |
| Kalteng | YOLOv8 Nano | 1/0 | 0/0 | 0 | 0 | 1 | 0.00% | 0.00% | 0.00% | 0 |
| Malaysia | RF-DETR Small (Baseline) | 0/1 | 0/1 | 1 | 0 | 0 | 100.00% | 100.00% | 100.00% | 0 |
| Malaysia | RF-DETR Small (No Horizontal Flip) | 0/1 | 0/1 | 1 | 0 | 0 | 100.00% | 100.00% | 100.00% | 0 |
| Malaysia | YOLO11 Nano | 0/1 | 0/2 | 1 | 1 | 0 | 50.00% | 100.00% | 66.67% | 0 |
| Malaysia | YOLOv8 Nano | 0/1 | 0/1 | 1 | 0 | 0 | 100.00% | 100.00% | 100.00% | 0 |

### 6.1 Analisis domain Pabrik

Pada sampel Pabrik, RF-DETR Small Baseline mendeteksi kedua objek Unripe tanpa false positive maupun false negative. RF-DETR A1 mendeteksi kedua objek Unripe tetapi juga menghasilkan satu prediksi tambahan berkelas Ripe.

YOLO11 Nano dan YOLOv8 Nano masing-masing menghasilkan satu true positive, dua false positive, dan satu false negative. Pada sampel ini, kedua model YOLO juga menunjukkan indikasi kesalahan kelas pada salah satu objek.

### 6.2 Analisis domain Kalteng

Pada sampel Kalteng, RF-DETR Small Baseline berhasil mendeteksi satu objek Unripe dengan benar. RF-DETR A1 dan YOLOv8 Nano tidak menghasilkan prediksi pada threshold yang digunakan.

YOLO11 Nano menghasilkan satu prediksi Unripe, tetapi IoU dengan anotasi tidak memenuhi ambang pencocokan 0.50. Oleh karena itu prediksi tersebut dihitung sebagai false positive, dan objek Ground Truth tetap dihitung sebagai false negative.

### 6.3 Analisis domain Malaysia

Pada sampel Malaysia, RF-DETR Small Baseline, RF-DETR A1, dan YOLOv8 Nano mendeteksi satu objek Ripe dengan benar tanpa false positive.

YOLO11 Nano juga menemukan objek Ripe, tetapi menghasilkan satu prediksi tambahan yang tidak memiliki pasangan Ground Truth.

### 6.4 Ringkasan demonstrasi

- **Pabrik:** RF-DETR Small (Baseline) — F1 100.00%.
- **Kalteng:** RF-DETR Small (Baseline) — F1 100.00%.
- **Malaysia:** RF-DETR Small (Baseline), RF-DETR Small (No Horizontal Flip), YOLOv8 Nano — F1 100.00%.

Hasil demonstrasi memperlihatkan bahwa perilaku model berbeda antar-domain dan antar-gambar. Temuan ini mendukung penggunaan skema benchmark lintas domain sebagai evaluasi yang lebih menyeluruh daripada hanya menguji satu domain.

## 7. Detail prediksi individual

Tabel berikut memuat prediksi individual dari seluruh 12 kombinasi model-domain. IoU hanya ditampilkan apabila prediksi mempunyai pasangan yang memenuhi kriteria pencocokan atau merupakan pasangan diagnostik lintas kelas.

| Domain | Model | No. | Class | Confidence | Status | Matched IoU |
| --- | --- | --- | --- | --- | --- | --- |
| Pabrik | RF-DETR Small (Baseline) | 1 | Unripe | 0.9096 | TP | 0.9184 |
| Pabrik | RF-DETR Small (Baseline) | 2 | Unripe | 0.7934 | TP | 0.8923 |
| Pabrik | RF-DETR Small (No Horizontal Flip) | 1 | Unripe | 0.8485 | TP | 0.9491 |
| Pabrik | RF-DETR Small (No Horizontal Flip) | 2 | Unripe | 0.6965 | TP | 0.8776 |
| Pabrik | RF-DETR Small (No Horizontal Flip) | 3 | Ripe | 0.4213 | FP | - |
| Pabrik | YOLO11 Nano | 1 | Ripe | 0.8087 | CLASS_MISMATCH | 0.9072 |
| Pabrik | YOLO11 Nano | 2 | Unripe | 0.6514 | TP | 0.9197 |
| Pabrik | YOLO11 Nano | 3 | Unripe | 0.2696 | FP | - |
| Pabrik | YOLOv8 Nano | 1 | Ripe | 0.8541 | CLASS_MISMATCH | 0.9041 |
| Pabrik | YOLOv8 Nano | 2 | Ripe | 0.3856 | FP | - |
| Pabrik | YOLOv8 Nano | 3 | Unripe | 0.3609 | TP | 0.9199 |
| Kalteng | RF-DETR Small (Baseline) | 1 | Unripe | 0.7527 | TP | 0.9581 |
| Kalteng | YOLO11 Nano | 1 | Unripe | 0.6525 | FP | - |
| Malaysia | RF-DETR Small (Baseline) | 1 | Ripe | 0.9193 | TP | 0.9828 |
| Malaysia | RF-DETR Small (No Horizontal Flip) | 1 | Ripe | 0.9037 | TP | 0.9736 |
| Malaysia | YOLO11 Nano | 1 | Ripe | 0.8861 | TP | 0.9635 |
| Malaysia | YOLO11 Nano | 2 | Ripe | 0.5461 | FP | - |
| Malaysia | YOLOv8 Nano | 1 | Ripe | 0.9284 | TP | 0.9550 |

## 8. Validasi implementasi

Pemeriksaan implementasi yang telah dilakukan:

| Pemeriksaan | Hasil |
|---|---|
| Ketersediaan checkpoint | 12/12 tersedia |
| Smoke test model-fold | 12/12 berhasil |
| Validasi urutan kelas | Berhasil |
| Inferensi RF-DETR optimized predictor | Berhasil |
| Inferensi YOLO11 dan YOLOv8 | Berhasil |
| Upload file gambar asli | Berhasil |
| Preview gambar | Berhasil |
| Visualisasi bounding box | Berhasil |
| Pengujian browser tiga domain | Berhasil |
| Konsolidasi perbandingan | 12 baris |
| Rekaman prediksi individual | 18 baris |

Jumlah kumulatif TP, FP, dan FN pada 12 pengujian sampel masing-masing adalah 11, 7, dan 5. Angka kumulatif ini hanya rekap demonstrasi, bukan metrik agregat benchmark.

### 8.1 Bukti Screenshot Demo

Galeri berikut mendokumentasikan seluruh 12 kombinasi model dan fold yang tersedia pada aplikasi. Klik gambar untuk membuka screenshot ukuran asli.

<table>
<thead><tr><th>Model</th><th>Pabrik</th><th>Kalteng</th><th>Malaysia</th></tr></thead>
<tbody>
<tr><th>RF-DETR Small (Baseline)</th><td><a href="screenshots/RF-DETR%20Small%20%28Baseline%29_Pabrik.png"><img src="screenshots/RF-DETR%20Small%20%28Baseline%29_Pabrik.png" alt="RF-DETR Small (Baseline) - Pabrik" width="320"></a></td><td><a href="screenshots/RF-DETR%20Small%20%28Baseline%29_Kalteng.png"><img src="screenshots/RF-DETR%20Small%20%28Baseline%29_Kalteng.png" alt="RF-DETR Small (Baseline) - Kalteng" width="320"></a></td><td><a href="screenshots/RF-DETR%20Small%20%28Baseline%29_Malaysia.png"><img src="screenshots/RF-DETR%20Small%20%28Baseline%29_Malaysia.png" alt="RF-DETR Small (Baseline) - Malaysia" width="320"></a></td></tr>
<tr><th>RF-DETR Small (No Horizontal Flip)</th><td><a href="screenshots/RF-DETR%20Small%20%28No%20Horizontal%20Flip%29_Pabrik.png"><img src="screenshots/RF-DETR%20Small%20%28No%20Horizontal%20Flip%29_Pabrik.png" alt="RF-DETR Small (No Horizontal Flip) - Pabrik" width="320"></a></td><td><a href="screenshots/RF-DETR%20Small%20%28No%20Horizontal%20Flip%29_Kalteng.png"><img src="screenshots/RF-DETR%20Small%20%28No%20Horizontal%20Flip%29_Kalteng.png" alt="RF-DETR Small (No Horizontal Flip) - Kalteng" width="320"></a></td><td><a href="screenshots/RF-DETR%20Small%20%28No%20Horizontal%20Flip%29_Malaysia.png"><img src="screenshots/RF-DETR%20Small%20%28No%20Horizontal%20Flip%29_Malaysia.png" alt="RF-DETR Small (No Horizontal Flip) - Malaysia" width="320"></a></td></tr>
<tr><th>YOLO11 Nano</th><td><a href="screenshots/YOLO11%20Nano_Pabrik.png"><img src="screenshots/YOLO11%20Nano_Pabrik.png" alt="YOLO11 Nano - Pabrik" width="320"></a></td><td><a href="screenshots/YOLO11%20Nano_Kalteng.png"><img src="screenshots/YOLO11%20Nano_Kalteng.png" alt="YOLO11 Nano - Kalteng" width="320"></a></td><td><a href="screenshots/YOLO11%20Nano_Malaysia.png"><img src="screenshots/YOLO11%20Nano_Malaysia.png" alt="YOLO11 Nano - Malaysia" width="320"></a></td></tr>
<tr><th>YOLOv8 Nano</th><td><a href="screenshots/YOLOv8%20Nano_Pabrik.png"><img src="screenshots/YOLOv8%20Nano_Pabrik.png" alt="YOLOv8 Nano - Pabrik" width="320"></a></td><td><a href="screenshots/YOLOv8%20Nano_Kalteng.png"><img src="screenshots/YOLOv8%20Nano_Kalteng.png" alt="YOLOv8 Nano - Kalteng" width="320"></a></td><td><a href="screenshots/YOLOv8%20Nano_Malaysia.png"><img src="screenshots/YOLOv8%20Nano_Malaysia.png" alt="YOLOv8 Nano - Malaysia" width="320"></a></td></tr>
</tbody>
</table>

## 9. Keterbatasan

1. Demonstrasi kuantitatif hanya menggunakan satu gambar terpilih dari setiap domain. Hasilnya tidak mewakili distribusi atau performa keseluruhan dataset.
2. Nilai F1 dari satu gambar dengan satu atau dua objek tidak dapat digunakan untuk menyimpulkan generalisasi model secara statistik.
3. Latency yang ditampilkan aplikasi merupakan waktu pemanggilan inferensi individual. Angka tersebut bukan benchmark latency dengan warm-up dan pengukuran berulang.
4. Benchmark kecepatan dan performa keseluruhan tetap merujuk pada hasil Progress 6.
5. Sistem menggunakan dua kelas, Unripe dan Ripe, sehingga tidak mengklaim mendeteksi seluruh tahapan kematangan.
6. Prototipe merupakan demonstrasi penelitian dan bukan sistem operasional untuk menentukan keputusan panen secara otomatis.

## 10. Kesimpulan

Progress 7 berhasil menghasilkan prototipe Gradio untuk demonstrasi deteksi kematangan TBS kelapa sawit menggunakan empat model pada tiga fold LODO.

Aplikasi berhasil melakukan upload gambar, memilih model dan fold, menjalankan inferensi, menampilkan visualisasi bounding box, kelas, confidence, jumlah deteksi, serta waktu pemanggilan inferensi.

Pengujian pada tiga sampel domain menunjukkan adanya perbedaan perilaku model antara Pabrik, Kalteng, dan Malaysia. Hasil ini berfungsi sebagai demonstrasi kualitatif dari penelitian lintas domain, sedangkan kesimpulan kuantitatif utama tetap didasarkan pada evaluasi menyeluruh Progress 6.

## 11. Artefak hasil

- [Perbandingan 12 kombinasi model-domain](single_image_comparison_all_domains.csv)
- [Prediksi individual 18 baris](single_image_detections_all_domains.csv)
- [Progress 6 report](../progress6/PROGRESS6_REPORT.md)
- 12 screenshot demo untuk seluruh kombinasi empat model dan tiga fold (lihat bagian 8.1 dan direktori `screenshots/`).

## 12. Hubungan dengan laporan akhir

Progress 7 melengkapi tahapan benchmark dengan menyediakan prototipe yang dapat digunakan untuk mendemonstrasikan hasil model. Laporan akhir perlu menggabungkan metodologi dan hasil Progress 1–6 dengan implementasi demo ini, serta tetap membedakan hasil benchmark keseluruhan dari hasil demonstrasi sampel.
