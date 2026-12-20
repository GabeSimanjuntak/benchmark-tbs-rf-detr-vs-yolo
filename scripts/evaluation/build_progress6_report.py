from pathlib import Path
import math
import pandas as pd

ROOT = Path.cwd()
REPORT_DIR = ROOT / "reports/progress6"
TABLE_DIR = REPORT_DIR / "tables"
FIGURE_DIR = REPORT_DIR / "figures"
CM_DIR = FIGURE_DIR / "confusion_matrices"

MODEL_NAMES = {
    "rfdetr_progress5_a1": "RF-DETR Progress 5 A1",
    "rfdetr_small_baseline": "RF-DETR Small Baseline",
    "yolo11n": "YOLO11n",
    "yolov8n": "YOLOv8n",
}
MODEL_ORDER = list(MODEL_NAMES)
FOLD_NAMES = {
    "lodo_1_pabrik": "Pabrik",
    "lodo_2_kalteng": "Kalteng",
    "lodo_3_malaysia": "Malaysia",
}
FOLD_ORDER = list(FOLD_NAMES)

FILES = {
    "macro": TABLE_DIR / "macro_summary.csv",
    "fold": TABLE_DIR / "per_fold_metrics.csv",
    "class": TABLE_DIR / "per_class_metrics_all.csv",
    "efficiency": TABLE_DIR / "efficiency_macro_summary.csv",
    "complexity": TABLE_DIR / "complexity_profile.csv",
    "errors": TABLE_DIR / "error_cases_all.csv",
}

for name, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(f"Required {name} file not found: {path}")

macro = pd.read_csv(FILES["macro"])
fold = pd.read_csv(FILES["fold"])
classes = pd.read_csv(FILES["class"])
eff = pd.read_csv(FILES["efficiency"])
complexity = pd.read_csv(FILES["complexity"])

def number(value, digits=2):
    if pd.isna(value):
        return "N/A"
    return f"{float(value):.{digits}f}"

def percentage(value):
    if pd.isna(value):
        return "N/A"
    return f"{float(value) * 100:.2f}%"

def mean_sd(mean, sd):
    if pd.isna(mean):
        return "N/A"
    return f"{float(mean)*100:.2f} ± {float(sd)*100:.2f}%"

def md_table(headers, rows):
    lines = [
        "| " + " | ".join(map(str, headers)) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x).replace("|", "\\|") for x in row) + " |")
    return "\n".join(lines)

def friendly_model(value):
    return MODEL_NAMES.get(value, value)

def friendly_fold(value):
    return FOLD_NAMES.get(value, value)

macro["model"] = pd.Categorical(
    macro["model"], categories=MODEL_ORDER, ordered=True
)
macro = macro.sort_values("model")
fold["model"] = pd.Categorical(
    fold["model"], categories=MODEL_ORDER, ordered=True
)
fold["fold"] = pd.Categorical(
    fold["fold"], categories=FOLD_ORDER, ordered=True
)
fold = fold.sort_values(["model", "fold"])
classes["model"] = pd.Categorical(
    classes["model"], categories=MODEL_ORDER, ordered=True
)
classes["fold"] = pd.Categorical(
    classes["fold"], categories=FOLD_ORDER, ordered=True
)
classes = classes.sort_values(["model", "fold", "class"])

# Macro performance: unweighted mean and standard deviation across three folds.
macro_rows = []
for _, r in macro.iterrows():
    macro_rows.append([
        friendly_model(r["model"]),
        mean_sd(r["map50_macro"], r["map50_std"]),
        mean_sd(r["map75_macro"], r["map75_std"]),
        mean_sd(r["map50_95_macro"], r["map50_95_std"]),
        mean_sd(r["precision_macro"], r["precision_std"]),
        mean_sd(r["recall_macro"], r["recall_std"]),
        mean_sd(r["f1_macro"], r["f1_std"]),
    ])

# Fold-level performance at the fixed confidence and IoU operating point.
fold_rows = []
for _, r in fold.iterrows():
    fold_rows.append([
        friendly_model(r["model"]),
        friendly_fold(r["fold"]),
        int(r["image_count"]),
        int(r["ground_truth_objects"]),
        percentage(r["map50"]),
        percentage(r["map75"]),
        percentage(r["map50_95"]),
        percentage(r["precision"]),
        percentage(r["recall"]),
        percentage(r["f1"]),
        int(r["tp"]),
        int(r["fp"]),
        int(r["fn"]),
    ])

# Per-class fixed-threshold metrics.
class_rows = []
for _, r in classes[classes["class"].isin(["Unripe", "Ripe"])].iterrows():
    class_rows.append([
        friendly_model(r["model"]),
        friendly_fold(r["fold"]),
        r["class"],
        percentage(r["map50"]),
        percentage(r["map50_95"]),
        percentage(r["precision_fixed"]),
        percentage(r["recall_fixed"]),
        percentage(r["f1_fixed"]),
        int(r["tp"]),
        int(r["fp"]),
        int(r["fn"]),
    ])

# THOP complexity profile is separate from the efficiency macro CSV.
complexity_map = complexity.set_index("model").to_dict("index")
eff_map = eff.set_index("model").to_dict("index")
complexity_key = {
    "rfdetr_progress5_a1": "rfdetr_small",
    "rfdetr_small_baseline": "rfdetr_small",
    "yolo11n": "yolo11n",
    "yolov8n": "yolov8n",
}

efficiency_rows = []
for model in MODEL_ORDER:
    e = eff_map[model]
    c = complexity_map.get(complexity_key[model], {})
    efficiency_rows.append([
        friendly_model(model),
        number(e.get("checkpoint_size_mb_mean")),
        number(e.get("parameters_m_mean"), 3),
        number(c.get("estimated_gflops_2x_macs"), 3),
        number(e.get("latency_mean_ms_mean"), 3),
        number(e.get("latency_p95_ms_mean"), 3),
        number(e.get("throughput_fps_mean"), 2),
        number(e.get("gpu_peak_increment_mb_mean"), 2),
    ])

# Determine the leading model for each fold by fixed-threshold F1.
fold_leaders = []
for fold_name in FOLD_ORDER:
    subset = fold[fold["fold"] == fold_name].copy()
    if not subset.empty:
        best = subset.sort_values("f1", ascending=False).iloc[0]
        fold_leaders.append(
            f"- **{friendly_fold(fold_name)}:** "
            f"{friendly_model(best['model'])}, F1 {percentage(best['f1'])}."
        )

# Macro leaders.
best_f1 = macro.loc[macro["f1_macro"].idxmax()]
best_map50 = macro.loc[macro["map50_macro"].idxmax()]
best_map = macro.loc[macro["map50_95_macro"].idxmax()]

# A1 versus baseline descriptive differences.
indexed_macro = macro.set_index("model")
a1 = indexed_macro.loc["rfdetr_progress5_a1"]
baseline = indexed_macro.loc["rfdetr_small_baseline"]
f1_diff_pp = (a1["f1_macro"] - baseline["f1_macro"]) * 100
map_diff_pp = (a1["map50_95_macro"] - baseline["map50_95_macro"]) * 100
map50_diff_pp = (a1["map50_macro"] - baseline["map50_macro"]) * 100

total_images = int(fold.drop_duplicates("fold")["image_count"].sum())
total_objects = int(
    fold.drop_duplicates("fold")["ground_truth_objects"].sum()
)

dataset_rows = [
    ["Pabrik", 79, 270],
    ["Kalteng", 278, 503],
    ["Malaysia", 69, 69],
    ["Total", total_images, total_objects],
]

# Confusion matrix links: 12 raw and 12 normalized matrices expected.
cm_rows = []
cm_found = 0
for model in MODEL_ORDER:
    for fold_name in FOLD_ORDER:
        prefix = f"{model}_{fold_name}"
        raw_name = f"{prefix}_confusion_matrix.png"
        norm_name = f"{prefix}_confusion_matrix_normalized.png"
        raw = CM_DIR / raw_name
        norm = CM_DIR / norm_name
        if raw.exists() and norm.exists():
            cm_found += 2
            cm_rows.append([
                friendly_model(model),
                friendly_fold(fold_name),
                f"[Raw]({raw.relative_to(REPORT_DIR).as_posix()})",
                f"[Normalized]({norm.relative_to(REPORT_DIR).as_posix()})",
            ])
        else:
            cm_rows.append([
                friendly_model(model),
                friendly_fold(fold_name),
                "MISSING" if not raw.exists() else "Available",
                "MISSING" if not norm.exists() else "Available",
            ])

report = f"""# Progress 6 — Evaluation and Analysis

## 1. Tujuan

Progress 6 mengevaluasi dan menganalisis checkpoint model yang telah dilatih pada tahap sebelumnya. Kegiatan mencakup evaluasi deteksi pada tiga domain pengujian LODO, analisis per kelas, confusion matrix, error analysis, visualisasi internal model, serta pengukuran efisiensi komputasi.

Tahap ini merupakan evaluasi checkpoint yang sudah tersedia, bukan pelatihan ulang model.

## 2. Dataset dan pembagian pengujian

Pengujian menggunakan tiga held-out domain. Kelas objek mengikuti urutan **0 = Unripe** dan **1 = Ripe**.

{md_table(["Domain", "Jumlah gambar", "Jumlah objek anotasi"], dataset_rows)}

Secara keseluruhan, pengujian mencakup **{total_images} gambar dan {total_objects} objek anotasi**. Jumlah gambar dan objek berbeda antar-domain; karena itu, hasil macro pada laporan ini memberikan bobot yang sama kepada setiap fold, bukan bobot berdasarkan jumlah gambar atau objek.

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

{md_table(
    ["Model", "mAP50", "mAP75", "mAP50–95", "Precision", "Recall", "F1"],
    macro_rows
)}

### Interpretasi

- **{friendly_model(best_map50["model"])}** menghasilkan macro mAP50 tertinggi, yaitu {percentage(best_map50["map50_macro"])}.
- **{friendly_model(best_map["model"])}** menghasilkan macro mAP50–95 tertinggi, yaitu {percentage(best_map["map50_95_macro"])}.
- **{friendly_model(best_f1["model"])}** menghasilkan macro F1 tertinggi, yaitu {percentage(best_f1["f1_macro"])}.

Dibandingkan RF-DETR Small Baseline, RF-DETR Progress 5 A1 memiliki selisih macro F1 sebesar **{f1_diff_pp:+.2f} percentage points**, selisih mAP50–95 sebesar **{map_diff_pp:+.2f} percentage points**, dan selisih mAP50 sebesar **{map50_diff_pp:+.2f} percentage points**. Perbedaan ini bersifat deskriptif. Tidak dilakukan uji signifikansi statistik, sehingga perbedaan tersebut tidak dinyatakan signifikan.

Standar deviasi antar-fold menunjukkan adanya variasi performa berdasarkan domain. Karena hanya terdapat tiga fold/domain, nilai macro perlu dibaca bersama hasil per-domain.

## 6. Hasil per fold

{md_table(
    ["Model", "Domain", "Gambar", "GT", "mAP50", "mAP75", "mAP50–95",
     "Precision", "Recall", "F1", "TP", "FP", "FN"],
    fold_rows
)}

### Model dengan F1 tertinggi pada setiap domain

{chr(10).join(fold_leaders)}

### Interpretasi lintas domain

Hasil menunjukkan bahwa performa model tidak seragam di seluruh domain. RF-DETR memberikan hasil yang lebih kuat pada domain Pabrik dan Kalteng secara umum. Sebaliknya, YOLOv8n memperoleh F1 yang lebih tinggi pada domain Malaysia dibandingkan model lainnya.

Temuan ini menunjukkan pentingnya evaluasi lintas domain: kesimpulan berdasarkan satu fold saja belum cukup untuk menggambarkan kemampuan generalisasi model pada seluruh kondisi pengujian.

## 7. Analisis per kelas

Precision, Recall, dan F1 pada tabel ini menggunakan threshold tetap yang sama dengan evaluasi fixed-threshold, yaitu confidence 0.25 dan IoU 0.50.

{md_table(
    ["Model", "Domain", "Kelas", "mAP50", "mAP50–95",
     "Precision", "Recall", "F1", "TP", "FP", "FN"],
    class_rows
)}

Tabel per kelas membantu mengidentifikasi perbedaan kesulitan deteksi antara kelas Unripe dan Ripe. Hasilnya perlu dibaca per domain karena distribusi objek pada setiap fold tidak sama.

File [per_class_metrics_all.csv](tables/per_class_metrics_all.csv) menyediakan seluruh metrik per kelas, sedangkan [error_cases_all.csv](tables/error_cases_all.csv) menyediakan rincian kasus kesalahan yang dikumpulkan dari evaluasi.

## 8. Confusion matrix dan error analysis

Confusion matrix tersedia dalam bentuk hitungan dan normalized untuk setiap kombinasi model-fold. Total gambar yang disalin dan diverifikasi adalah **{cm_found}/24 file**.

{md_table(["Model", "Domain", "Confusion matrix", "Normalized"], cm_rows)}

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

{md_table(
    ["Model", "Checkpoint (MB)", "Parameter (M)",
     "Estimasi GFLOPs*", "Mean latency (ms)", "P95 (ms)",
     "Throughput (FPS)", "GPU peak increment (MB)"],
    efficiency_rows
)}

YOLOv8n mencatat mean latency terendah dan throughput tertinggi pada lingkungan server benchmark. RF-DETR memiliki jumlah parameter dan ukuran checkpoint yang lebih besar pada konfigurasi yang diuji.

\\* **Estimasi GFLOPs** berasal dari profil THOP dengan pendekatan 2 × MACs. Nilai ini merupakan estimasi kompleksitas, bukan pengukuran FLOPs definitif. Profil RF-DETR Small digunakan untuk kedua varian RF-DETR karena keduanya menggunakan arsitektur Small. Kolom GFLOPs pada tabel efisiensi macro asli kosong; angka di atas diambil dari file profil kompleksitas terpisah.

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
"""

out = REPORT_DIR / "PROGRESS6_REPORT.md"
out.write_text(report, encoding="utf-8")

# Basic report integrity checks.
checks = {
    "report_exists": out.exists(),
    "report_nonempty": out.stat().st_size > 5000,
    "all_12_fold_rows": len(fold) == 12,
    "all_24_class_rows": len(classes[classes["class"].isin(["Unripe", "Ripe"])]) == 24,
    "all_24_confusion_images": cm_found == 24,
    "contact_predictions_exists": (FIGURE_DIR / "contact_predictions.png").exists(),
    "contact_features_exists": (FIGURE_DIR / "contact_internal_features.png").exists(),
}

print("\n===== REPORT GENERATED =====")
print("Path:", out)
print("Size:", f"{out.stat().st_size:,} bytes")
print("Lines:", len(report.splitlines()))

print("\n===== INTEGRITY CHECKS =====")
for name, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'} | {name}")

if not all(checks.values()):
    raise SystemExit("Report integrity check failed.")

print("\nRESULT: all report checks passed.")
