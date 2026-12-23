from pathlib import Path
import csv

ROOT = Path.cwd()
REPORT_DIR = ROOT / "reports/progress7"

SUMMARY = REPORT_DIR / "single_image_comparison_all_domains.csv"
DETECTIONS = REPORT_DIR / "single_image_detections_all_domains.csv"

if not SUMMARY.is_file() or not DETECTIONS.is_file():
    raise FileNotFoundError(
        "File konsolidasi Progress 7 belum lengkap."
    )

with SUMMARY.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

with DETECTIONS.open(newline="", encoding="utf-8") as f:
    detections = list(csv.DictReader(f))

if len(rows) != 12:
    raise ValueError(f"Expected 12 comparison rows, found {len(rows)}")

fold_order = [
    "lodo_1_pabrik",
    "lodo_2_kalteng",
    "lodo_3_malaysia",
]

fold_labels = {
    "lodo_1_pabrik": "Pabrik",
    "lodo_2_kalteng": "Kalteng",
    "lodo_3_malaysia": "Malaysia",
}

model_order = [
    "rfdetr_small_baseline",
    "rfdetr_progress5_a1",
    "yolo11n",
    "yolov8n",
]

model_labels = {
    "rfdetr_small_baseline": "RF-DETR Small (Baseline)",
    "rfdetr_progress5_a1": "RF-DETR Small (No Horizontal Flip)",
    "yolo11n": "YOLO11 Nano",
    "yolov8n": "YOLOv8 Nano",
}

def percent(value):
    return f"{float(value) * 100:.2f}%"

def number(value):
    return f"{float(value):.4f}"

def md_table(headers, data):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for item in data:
        lines.append("| " + " | ".join(str(x) for x in item) + " |")
    return "\n".join(lines)

# Enforce one result for each model-fold combination.
index = {}
for row in rows:
    key = (row["fold"], row["model"])
    if key in index:
        raise ValueError(f"Duplicate result: {key}")
    index[key] = row

for fold in fold_order:
    for model in model_order:
        if (fold, model) not in index:
            raise ValueError(f"Missing result: {fold}/{model}")

# Aggregate predicted class counts from individual prediction rows.
prediction_counts = {}

for fold in fold_order:
    for model in model_order:
        subset = [
            d for d in detections
            if d["fold"] == fold and d["model"] == model
        ]

        unripe = sum(d["class"] == "Unripe" for d in subset)
        ripe = sum(d["class"] == "Ripe" for d in subset)

        prediction_counts[(fold, model)] = (unripe, ripe)

# Verify total prediction count matches summary.
for key, row in index.items():
    actual = sum(prediction_counts[key])
    expected = int(row["prediction_count"])
    if actual != expected:
        raise ValueError(
            f"Prediction count mismatch for {key}: "
            f"summary={expected}, detections={actual}"
        )

# Ground truth consistency: one sample image per domain.
sample_rows = []
for fold in fold_order:
    subset = [index[(fold, model)] for model in model_order]

    gt_signatures = {
        (
            int(r["gt_count"]),
            int(r["unripe_gt"]),
            int(r["ripe_gt"]),
            r["image"],
        )
        for r in subset
    }

    if len(gt_signatures) != 1:
        raise ValueError(f"Inconsistent Ground Truth within {fold}")

    gt_count, unripe_gt, ripe_gt, image_name = next(iter(gt_signatures))

    sample_rows.append([
        fold_labels[fold],
        image_name,
        gt_count,
        unripe_gt,
        ripe_gt,
    ])

# Main comparison table.
comparison_rows = []

for fold in fold_order:
    for model in model_order:
        r = index[(fold, model)]
        pred_unripe, pred_ripe = prediction_counts[(fold, model)]

        comparison_rows.append([
            fold_labels[fold],
            model_labels[model],
            f"{r['unripe_gt']}/{r['ripe_gt']}",
            f"{pred_unripe}/{pred_ripe}",
            r["tp"],
            r["fp"],
            r["fn"],
            percent(r["precision"]),
            percent(r["recall"]),
            percent(r["f1"]),
            r["class_mismatch_pairs"],
        ])

# Detection rows for detailed appendix.
detection_rows = []
for fold in fold_order:
    for model in model_order:
        subset = [
            d for d in detections
            if d["fold"] == fold and d["model"] == model
        ]
        for d in sorted(subset, key=lambda x: int(x["prediction_no"])):
            detection_rows.append([
                fold_labels[fold],
                model_labels[model],
                d["prediction_no"],
                d["class"],
                number(d["confidence"]),
                d["status"],
                (
                    number(d["matched_iou"])
                    if d.get("matched_iou") not in ("", None)
                    else "-"
                ),
            ])

# Best models per sample, allowing ties.
leader_lines = []
for fold in fold_order:
    subset = [index[(fold, model)] for model in model_order]
    best_f1 = max(float(r["f1"]) for r in subset)
    leaders = [
        model_labels[r["model"]]
        for r in subset
        if abs(float(r["f1"]) - best_f1) < 1e-9
    ]

    leader_lines.append(
        f"- **{fold_labels[fold]}:** "
        f"{', '.join(leaders)} — F1 {best_f1 * 100:.2f}%."
    )

total_predictions = len(detections)
total_tp = sum(int(r["tp"]) for r in rows)
total_fp = sum(int(r["fp"]) for r in rows)
total_fn = sum(int(r["fn"]) for r in rows)

report = f"""# Progress 7 — Prototype and Demonstration Report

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

${md_table(
    ["Domain", "Nama gambar", "GT total", "GT Unripe", "GT Ripe"],
    sample_rows
)}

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

${md_table(
    ["Domain", "Model", "GT U/R", "Pred U/R", "TP", "FP", "FN",
     "Precision", "Recall", "F1", "Class mismatch"],
    comparison_rows
)}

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

${chr(10).join(leader_lines)}

Hasil demonstrasi memperlihatkan bahwa perilaku model berbeda antar-domain dan antar-gambar. Temuan ini mendukung penggunaan skema benchmark lintas domain sebagai evaluasi yang lebih menyeluruh daripada hanya menguji satu domain.

## 7. Detail prediksi individual

Tabel berikut memuat prediksi individual dari seluruh 12 kombinasi model-domain. IoU hanya ditampilkan apabila prediksi mempunyai pasangan yang memenuhi kriteria pencocokan atau merupakan pasangan diagnostik lintas kelas.

${md_table(
    ["Domain", "Model", "No.", "Class", "Confidence", "Status", "Matched IoU"],
    detection_rows
)}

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
| Rekaman prediksi individual | {total_predictions} baris |

Jumlah kumulatif TP, FP, dan FN pada 12 pengujian sampel masing-masing adalah {total_tp}, {total_fp}, dan {total_fn}. Angka kumulatif ini hanya rekap demonstrasi, bukan metrik agregat benchmark.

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
- Screenshot demo: lihat direktori \`screenshots/\` setelah bukti tampilan disalin ke repository.

## 12. Hubungan dengan laporan akhir

Progress 7 melengkapi tahapan benchmark dengan menyediakan prototipe yang dapat digunakan untuk mendemonstrasikan hasil model. Laporan akhir perlu menggabungkan metodologi dan hasil Progress 1–6 dengan implementasi demo ini, serta tetap membedakan hasil benchmark keseluruhan dari hasil demonstrasi sampel.
"""

output = REPORT_DIR / "PROGRESS7_REPORT.md"
output.write_text(report, encoding="utf-8")

# Create screenshot evidence directory and instructions.
screenshot_dir = REPORT_DIR / "screenshots"
screenshot_dir.mkdir(parents=True, exist_ok=True)

(screenshot_dir / "README.md").write_text(
    """# Progress 7 Screenshot Evidence

Simpan screenshot final dari browser Gradio di direktori ini.

File yang disarankan:
- `01_demo_home.png`
- `02_pabrik_rfdetr_baseline.png`
- `03_pabrik_rfdetr_a1.png`
- `04_pabrik_yolo11n.png`
- `05_pabrik_yolov8n.png`
- `06_kalteng_rfdetr_a1.png`
- `07_malaysia_rfdetr_a1.png`

Pastikan screenshot memperlihatkan gambar input, model, fold, hasil bounding box,
ringkasan prediksi, dan waktu inferensi.
""",
    encoding="utf-8",
)

print("===== PROGRESS 7 REPORT GENERATED =====")
print("Report:", output)
print("Size:", output.stat().st_size, "bytes")
print("Comparison rows:", len(rows))
print("Detection rows:", len(detections))
print("Screenshot directory:", screenshot_dir)

assert len(rows) == 12
assert len(detections) == 18
assert output.stat().st_size > 5000

print("RESULT: PASS")
