#!/usr/bin/env python3
"""Analyze Progress 5 RF-DETR experiments from runs/progress5/metrics.csv.

This script is read-only with respect to training outputs. It writes reports and
figures to reports/progress5_analysis by default.

Requirements:
    python -m pip install pandas matplotlib

Run from the repository root:
    python analyze_progress5.py
    python analyze_progress5.py --root . --output reports/progress5_analysis
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd


EXPERIMENT_LABELS = {
    "A0_complete": "A0 Complete",
    "A1_without_horizontal_flip_albu": "A1 No H-Flip (Albumentations NoOp)",
    "A1_without_horizontal_flip": "A1 Legacy (Torchvision)",
    "T0_baseline": "T0 Baseline",
    "T1_lower_lr": "T1 Lower LR",
    "T2_higher_lr": "T2 Higher LR",
}
EXPERIMENT_ORDER = list(EXPERIMENT_LABELS)
FOLD_LABELS = {
    "lodo_1_pabrik": "LODO 1 - Pabrik",
    "lodo_2_kalteng": "LODO 2 - Kalteng",
    "lodo_3_malaysia": "LODO 3 - Malaysia",
}
FOLD_ORDER = list(FOLD_LABELS)
MAIN_METRICS = [
    "val/F1",
    "val/mAP_50",
    "val/mAP_50_95",
    "val/mAP_75",
    "val/mAR",
    "val/precision",
    "val/recall",
]
ALL_VAL_METRICS = MAIN_METRICS + [
    "val/ema_mAP_50",
    "val/ema_mAP_50_95",
    "val/ema_mAP_75",
    "val/ema_mAR",
]
TRAIN_METRICS = [
    "train/loss",
    "train/loss_bbox",
    "train/loss_ce",
    "train/loss_giou",
]
LR_COLUMNS = ["train/lr", "train/lr_max", "train/lr_min"]
CONFIG_LINE_RE = re.compile(
    r"learning.?rate|(^|[^a-z])lr([^a-z]|$)|batch.?size|epochs?|horizontal.?flip|\bflip\b|"
    r"augment|weight.?decay|optimizer|warm.?up|img.?size|image.?size|resolution|dataset|seed",
    re.IGNORECASE,
)
SKIP_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache",
    ".pytest_cache", "site-packages", "datasets", "dataset", "data", "cache",
}


def safe_float_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def finite_values(series: pd.Series) -> pd.Series:
    nums = safe_float_series(series).dropna()
    if nums.empty:
        return nums
    return nums[nums.map(math.isfinite)]


def experiment_and_fold(path: Path, metrics_root: Path) -> tuple[str, str]:
    """Parse .../progress5/<group>/<experiment>/<fold>/metrics.csv."""
    try:
        parts = path.parent.relative_to(metrics_root).parts
    except ValueError:
        parts = path.parent.parts

    # Cari folder LODO, lalu ambil nama eksperimen tepat sebelumnya.
    # Folder group (ablation/tuning) tidak dianggap sebagai eksperimen.
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] in FOLD_LABELS:
            experiment = parts[idx - 1] if idx >= 1 else "unknown"
            return experiment, parts[idx]

    # Fallback jika struktur folder berbeda.
    if len(parts) >= 2:
        return parts[-2], parts[-1]
    if len(parts) == 1:
        return parts[0], "unknown"
    return "unknown", "unknown"

def read_metrics(path: Path) -> pd.DataFrame:
    # Keep blank metric cells as NaN; convert known numeric columns safely.
    df = pd.read_csv(path, encoding="utf-8-sig")
    for col in df.columns:
        if col in {"epoch", "step"} or col.startswith("train/") or col.startswith("val/"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def get_last_validation_row(df: pd.DataFrame) -> tuple[pd.Series | None, int]:
    present = [c for c in ALL_VAL_METRICS if c in df.columns]
    if not present:
        return None, 0
    mask = df[present].notna().any(axis=1)
    valid = df.loc[mask]
    if valid.empty:
        return None, 0
    return valid.iloc[-1], int(mask.sum())


def scan_config_candidates(root: Path, metrics_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inventory likely config/log files and extract lines relevant to hyperparameters."""
    search_roots = [metrics_root, root / "configs", root / "config", root / "scripts"]
    candidates: list[dict] = []
    key_lines: list[dict] = []
    seen: set[Path] = set()

    for search_root in search_roots:
        if not search_root.exists():
            continue
        for current, dirs, files in __import__("os").walk(search_root):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            current_path = Path(current)
            for filename in files:
                path = current_path / filename
                try:
                    resolved = path.resolve()
                except OSError:
                    resolved = path
                if resolved in seen:
                    continue
                seen.add(resolved)

                lower_name = filename.lower()
                suffix = path.suffix.lower()
                # Avoid model weights, image data, and large/binary files.
                if suffix not in {".yaml", ".yml", ".json", ".toml", ".txt", ".log", ".py", ".sh", ".cfg", ".ini"}:
                    continue
                if not any(token in lower_name for token in ("config", "args", "train", "hyper", "experiment", "log", "setting", "hparam")):
                    continue
                try:
                    size = path.stat().st_size
                    if size > 1_000_000:
                        continue
                    content = path.read_text(encoding="utf-8", errors="ignore")
                except (OSError, UnicodeError):
                    continue

                try:
                    relative = str(path.relative_to(root))
                except ValueError:
                    relative = str(path)
                candidates.append({
                    "path": relative,
                    "extension": suffix,
                    "size_bytes": size,
                })
                for line_no, line in enumerate(content.splitlines(), start=1):
                    clean = line.strip()
                    if clean and CONFIG_LINE_RE.search(clean):
                        key_lines.append({
                            "path": relative,
                            "line_number": line_no,
                            "matched_config_line": clean[:500],
                        })

    candidates_df = pd.DataFrame(candidates, columns=["path", "extension", "size_bytes"])
    lines_df = pd.DataFrame(key_lines, columns=["path", "line_number", "matched_config_line"])
    if not candidates_df.empty:
        candidates_df = candidates_df.sort_values("path")
    if not lines_df.empty:
        lines_df = lines_df.sort_values(["path", "line_number"])
    return candidates_df, lines_df


def make_history_rows(experiment: str, fold: str, df: pd.DataFrame, source: str):
    training_parts = []
    if "epoch" in df.columns:
        cols = [c for c in TRAIN_METRICS if c in df.columns]
        if cols:
            train = df[["epoch"] + cols].dropna(subset=["epoch"])
            if not train.empty:
                # Average all recorded training steps within each epoch.
                grouped = train.groupby("epoch", as_index=False)[cols].mean()
                grouped.insert(0, "fold", fold)
                grouped.insert(0, "experiment", experiment)
                grouped["source_csv"] = source
                training_parts.append(grouped)

    validation_parts = []
    if "epoch" in df.columns:
        cols = [c for c in ALL_VAL_METRICS if c in df.columns]
        if cols:
            val = df[["epoch"] + cols].dropna(subset=["epoch"])
            val = val.loc[val[cols].notna().any(axis=1)]
            if not val.empty:
                # Keep one record per epoch (the last recorded validation row).
                val = val.groupby("epoch", as_index=False).last()
                val.insert(0, "fold", fold)
                val.insert(0, "experiment", experiment)
                val["source_csv"] = source
                validation_parts.append(val)

    return training_parts, validation_parts


def create_line_chart(history: pd.DataFrame, fold: str, y_col: str, title: str,
                      ylabel: str, output_path: Path, y_as_percent: bool = False):
    import matplotlib.pyplot as plt

    subset = history.loc[history["fold"] == fold].copy()
    if subset.empty or y_col not in subset.columns or subset[y_col].notna().sum() == 0:
        return False

    fig, ax = plt.subplots(figsize=(10, 6))
    for exp in EXPERIMENT_ORDER:
        part = subset.loc[subset["experiment"] == exp].sort_values("epoch")
        if part.empty or part[y_col].notna().sum() == 0:
            continue
        values = part[y_col] * 100 if y_as_percent else part[y_col]
        ax.plot(part["epoch"], values, label=EXPERIMENT_LABELS.get(exp, exp), linewidth=1.8)
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return True


def create_comparison_chart(comparison: pd.DataFrame, output_path: Path):
    import matplotlib.pyplot as plt

    metrics = ["val/F1", "val/mAP_50", "val/mAP_50_95"]
    available = [m for m in metrics if f"{m}_mean" in comparison.columns]
    if not available or comparison.empty:
        return False

    ordered = comparison.set_index("experiment").reindex(EXPERIMENT_ORDER).dropna(how="all")
    if ordered.empty:
        return False

    fig, ax = plt.subplots(figsize=(11, 6))
    x = list(range(len(ordered.index)))
    width = 0.24
    for i, metric in enumerate(available):
        vals = ordered[f"{metric}_mean"] * 100
        offsets = [v + (i - (len(available) - 1) / 2) * width for v in x]
        ax.bar(offsets, vals, width=width, label=metric.replace("val/", "").replace("_", " "))
    ax.set_xticks(x)
    ax.set_xticklabels([EXPERIMENT_LABELS.get(e, e) for e in ordered.index], rotation=12, ha="right")
    ax.set_ylabel("Macro-average across three LODO folds (%)")
    ax.set_title("Progress 5 - Mean validation metrics by configuration")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return True


def paired_delta(per_fold: pd.DataFrame, comparisons: Iterable[tuple[str, str, str]]) -> pd.DataFrame:
    rows = []
    indexed = per_fold.set_index(["experiment", "fold"])
    for label, left, right in comparisons:
        for fold in FOLD_ORDER:
            if (left, fold) not in indexed.index or (right, fold) not in indexed.index:
                continue
            lrow = indexed.loc[(left, fold)]
            rrow = indexed.loc[(right, fold)]
            row = {"comparison": label, "fold": fold, "fold_label": FOLD_LABELS.get(fold, fold),
                   "left_experiment": left, "right_experiment": right}
            for metric in MAIN_METRICS:
                lv = lrow.get(metric)
                rv = rrow.get(metric)
                row[f"delta_{metric.replace('/', '_')}_pp"] = (lv - rv) * 100 if pd.notna(lv) and pd.notna(rv) else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)


def build_report(out_dir: Path, per_fold: pd.DataFrame, comparison: pd.DataFrame,
                 file_audit: pd.DataFrame, config_candidates: pd.DataFrame,
                 config_lines: pd.DataFrame) -> None:
    lines = []
    lines.append("PROGRESS 5 - RF-DETR EXPERIMENT ANALYSIS")
    lines.append("=" * 56)
    lines.append(f"Metrics CSV files found: {len(file_audit)}")
    if not file_audit.empty:
        lines.append(f"Files with at least one validation row: {int((file_audit['validation_rows'] > 0).sum())}")
        lines.append(f"Total validation records: {int(file_audit['validation_rows'].sum())}")
    lines.append("")
    lines.append("MEAN PERFORMANCE (macro-average across the three LODO folds)")
    lines.append("Note: domain-fold standard deviation describes domain spread, not seed-to-seed variation.")
    if not comparison.empty:
        ordered = comparison.sort_values("val/mAP_50_95_mean", ascending=False)
        for _, row in ordered.iterrows():
            exp = row["experiment"]
            name = EXPERIMENT_LABELS.get(exp, exp)
            f1 = row.get("val/F1_mean", float("nan"))
            map50 = row.get("val/mAP_50_mean", float("nan"))
            map5095 = row.get("val/mAP_50_95_mean", float("nan"))
            lines.append(f"- {name}: F1={f1:.4f}, mAP50={map50:.4f}, mAP50-95={map5095:.4f}")
    lines.append("")
    lines.append("CONFIGURATION FILE INVENTORY")
    lines.append(f"Candidate files found: {len(config_candidates)}")
    lines.append(f"Relevant parameter/config lines extracted: {len(config_lines)}")
    if not config_candidates.empty:
        for path in config_candidates["path"].head(30):
            lines.append(f"- {path}")
    lines.append("")
    lines.append("IMPORTANT INTERPRETATION NOTES")
    lines.append("- Metrics are taken from the last validation row recorded in each metrics.csv.")
    lines.append("- The comparison gives equal weight to Pabrik, Kalteng, and Malaysia.")
    lines.append("- Validation results are not a substitute for final held-out test-set evaluation.")
    lines.append("- Learning-rate values are audited from non-empty train/lr columns; original run configs should be checked as well.")
    (out_dir / "progress5_analysis_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Progress 5 metrics.csv files.")
    parser.add_argument("--root", default=".", help="Project root (default: current directory).")
    parser.add_argument("--metrics-root", default="runs/progress5", help="Metrics directory relative to project root.")
    parser.add_argument("--output", default="reports/progress5_analysis", help="Output directory relative to project root.")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    metrics_root = (root / args.metrics_root).resolve()
    out_dir = (root / args.output).resolve()

    if not metrics_root.exists():
        print(f"ERROR: metrics directory not found: {metrics_root}", file=sys.stderr)
        return 2

    csv_files = sorted(
        path for path in metrics_root.rglob("metrics.csv")
        if "interrupted_attempts" not in path.relative_to(metrics_root).parts
    )
    if not csv_files:
        print(f"ERROR: no metrics.csv files found under {metrics_root}", file=sys.stderr)
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    per_fold_rows: list[dict] = []
    file_audit_rows: list[dict] = []
    train_histories: list[pd.DataFrame] = []
    validation_histories: list[pd.DataFrame] = []
    schema_sets: dict[str, list[str]] = {}

    print(f"Project root: {root}")
    print(f"Metrics directory: {metrics_root}")
    print(f"Output directory: {out_dir}")
    print(f"metrics.csv found: {len(csv_files)}")

    for path in csv_files:
        experiment, fold = experiment_and_fold(path, metrics_root)
        try:
            df = read_metrics(path)
        except Exception as exc:
            print(f"WARNING: failed to read {path}: {exc}")
            continue

        rel_path = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
        schema_sets[rel_path] = list(df.columns)
        last_val, val_count = get_last_validation_row(df)

        audit = {
            "experiment": experiment,
            "experiment_label": EXPERIMENT_LABELS.get(experiment, experiment),
            "fold": fold,
            "fold_label": FOLD_LABELS.get(fold, fold),
            "source_csv": rel_path,
            "total_rows": len(df),
            "validation_rows": val_count,
            "last_validation_epoch": last_val.get("epoch") if last_val is not None and "epoch" in last_val.index else None,
            "last_validation_step": last_val.get("step") if last_val is not None and "step" in last_val.index else None,
            "column_count": len(df.columns),
        }
        for col in LR_COLUMNS:
            vals = finite_values(df[col]) if col in df.columns else pd.Series(dtype=float)
            audit[f"{col}_count"] = len(vals)
            audit[f"{col}_min"] = vals.min() if not vals.empty else float("nan")
            audit[f"{col}_max"] = vals.max() if not vals.empty else float("nan")
            audit[f"{col}_last_nonempty"] = vals.iloc[-1] if not vals.empty else float("nan")
        file_audit_rows.append(audit)

        row = {
            "experiment": experiment,
            "experiment_label": EXPERIMENT_LABELS.get(experiment, experiment),
            "fold": fold,
            "fold_label": FOLD_LABELS.get(fold, fold),
            "source_csv": rel_path,
            "total_rows": len(df),
            "validation_rows": val_count,
            "last_validation_epoch": audit["last_validation_epoch"],
            "last_validation_step": audit["last_validation_step"],
        }
        for metric in ALL_VAL_METRICS:
            row[metric] = last_val.get(metric) if last_val is not None and metric in last_val.index else float("nan")
        per_fold_rows.append(row)

        train_parts, val_parts = make_history_rows(experiment, fold, df, rel_path)
        train_histories.extend(train_parts)
        validation_histories.extend(val_parts)

    per_fold = pd.DataFrame(per_fold_rows)
    file_audit = pd.DataFrame(file_audit_rows)
    if not per_fold.empty:
        per_fold["_exp_order"] = per_fold["experiment"].map({e: i for i, e in enumerate(EXPERIMENT_ORDER)}).fillna(999)
        per_fold["_fold_order"] = per_fold["fold"].map({f: i for i, f in enumerate(FOLD_ORDER)}).fillna(999)
        per_fold = per_fold.sort_values(["_exp_order", "_fold_order"]).drop(columns=["_exp_order", "_fold_order"])
    if not file_audit.empty:
        file_audit = file_audit.sort_values(["experiment", "fold"])

    # Aggregate each of the three domains with equal weight.
    comparison_rows = []
    for experiment, group in per_fold.groupby("experiment"):
        out = {"experiment": experiment,
               "experiment_label": EXPERIMENT_LABELS.get(experiment, experiment),
               "n_folds": int(group["fold"].nunique())}
        for metric in MAIN_METRICS:
            values = finite_values(group[metric]) if metric in group.columns else pd.Series(dtype=float)
            out[f"{metric}_mean"] = values.mean() if not values.empty else float("nan")
            out[f"{metric}_std_domain"] = values.std(ddof=0) if not values.empty else float("nan")
            out[f"{metric}_min"] = values.min() if not values.empty else float("nan")
            out[f"{metric}_max"] = values.max() if not values.empty else float("nan")
        comparison_rows.append(out)
    comparison = pd.DataFrame(comparison_rows)
    if not comparison.empty:
        comparison["_order"] = comparison["experiment"].map({e: i for i, e in enumerate(EXPERIMENT_ORDER)}).fillna(999)
        comparison = comparison.sort_values("_order").drop(columns="_order")

    train_history = pd.concat(train_histories, ignore_index=True) if train_histories else pd.DataFrame()
    validation_history = pd.concat(validation_histories, ignore_index=True) if validation_histories else pd.DataFrame()

    # Save tables.
    per_fold.to_csv(out_dir / "progress5_per_fold_summary.csv", index=False, float_format="%.8f")
    comparison.to_csv(out_dir / "progress5_config_comparison.csv", index=False, float_format="%.8f")
    file_audit.to_csv(out_dir / "progress5_file_and_lr_audit.csv", index=False, float_format="%.10g")
    if not train_history.empty:
        train_history.to_csv(out_dir / "progress5_training_history.csv", index=False, float_format="%.8f")
    if not validation_history.empty:
        validation_history.to_csv(out_dir / "progress5_validation_history.csv", index=False, float_format="%.8f")

    # Paired comparisons in percentage points (pp), matched within the same LODO fold.
    # Primary controlled ablation: both use Albumentations backend.
    ablation = paired_delta(
        per_fold,
        [(
            "A0 Complete - A1 NoOp (Albumentations)",
            "A0_complete",
            "A1_without_horizontal_flip_albu",
        )],
    )

    # Preserve the original Torchvision-based A1 as historical reference.
    ablation_legacy = paired_delta(
        per_fold,
        [(
            "A0 Complete - A1 Legacy (Torchvision)",
            "A0_complete",
            "A1_without_horizontal_flip",
        )],
    )
    tuning = paired_delta(per_fold, [
        ("T1 Lower LR - T0 Baseline", "T1_lower_lr", "T0_baseline"),
        ("T2 Higher LR - T0 Baseline", "T2_higher_lr", "T0_baseline"),
    ])
    ablation.to_csv(
        out_dir / "progress5_ablation_deltas_pp.csv",
        index=False,
        float_format="%.6f",
    )
    ablation_legacy.to_csv(
        out_dir / "progress5_ablation_legacy_deltas_pp.csv",
        index=False,
        float_format="%.6f",
    )
    tuning.to_csv(out_dir / "progress5_tuning_deltas_pp.csv", index=False, float_format="%.6f")

    # Detect inconsistent schemas.
    schema_rows = []
    for source, cols in schema_sets.items():
        schema_rows.append({"source_csv": source, "column_count": len(cols), "columns": " | ".join(cols)})
    pd.DataFrame(schema_rows).to_csv(out_dir / "progress5_schema_audit.csv", index=False)

    config_candidates, config_lines = scan_config_candidates(root, metrics_root)

    # Interrupted attempts are archived, not part of the official experiment set.
    if not config_candidates.empty and "path" in config_candidates.columns:
        config_candidates = config_candidates[
            ~config_candidates["path"].astype(str).str.contains("interrupted_attempts", regex=False)
        ].reset_index(drop=True)

    if not config_lines.empty and "path" in config_lines.columns:
        config_lines = config_lines[
            ~config_lines["path"].astype(str).str.contains("interrupted_attempts", regex=False)
        ].reset_index(drop=True)

    config_candidates.to_csv(out_dir / "progress5_config_candidates.csv", index=False)
    config_lines.to_csv(out_dir / "progress5_config_key_lines.csv", index=False)

    # Generate readable plots: one set per domain, with all five configurations.
    if not train_history.empty:
        for fold in FOLD_ORDER:
            create_line_chart(
                train_history, fold, "train/loss",
                f"Training loss by epoch - {FOLD_LABELS.get(fold, fold)}",
                "Mean training loss per epoch",
                out_dir / f"training_loss_{fold}.png",
            )
    if not validation_history.empty:
        for fold in FOLD_ORDER:
            create_line_chart(
                validation_history, fold, "val/mAP_50_95",
                f"Validation mAP@50:95 by epoch - {FOLD_LABELS.get(fold, fold)}",
                "mAP@50:95 (%)", out_dir / f"validation_map5095_{fold}.png", y_as_percent=True,
            )
            create_line_chart(
                validation_history, fold, "val/mAP_50",
                f"Validation mAP@50 by epoch - {FOLD_LABELS.get(fold, fold)}",
                "mAP@50 (%)", out_dir / f"validation_map50_{fold}.png", y_as_percent=True,
            )
    if not comparison.empty:
        create_comparison_chart(comparison, out_dir / "progress5_mean_metrics_comparison.png")

    build_report(out_dir, per_fold, comparison, file_audit, config_candidates, config_lines)

    # Console summary and validation checks.
    print("\n=== AUDIT RESULT ===")
    print(f"CSV successfully read: {len(file_audit)} / {len(csv_files)}")
    print(f"Files with validation metrics: {int((file_audit['validation_rows'] > 0).sum()) if not file_audit.empty else 0} / {len(file_audit)}")
    if not file_audit.empty:
        print("Validation row counts:")
        print(file_audit[["experiment", "fold", "total_rows", "validation_rows", "last_validation_epoch"]].to_string(index=False))
    print("\n=== MACRO-AVERAGE COMPARISON (values are fractions 0-1) ===")
    display_cols = ["experiment_label", "n_folds", "val/F1_mean", "val/mAP_50_mean", "val/mAP_50_95_mean", "val/precision_mean", "val/recall_mean"]
    if not comparison.empty:
        print(comparison[display_cols].to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\n=== CONFIG / LEARNING-RATE AUDIT ===")
    print(f"Likely config/log files: {len(config_candidates)}")
    print(f"Relevant key-value lines extracted: {len(config_lines)}")
    if not file_audit.empty:
        for col in LR_COLUMNS:
            count = int(file_audit[f"{col}_count"].sum())
            print(f"{col}: {count} non-empty recorded values across all runs")
    print(f"\nAll outputs saved to: {out_dir}")
    print("No training was started and no metrics.csv file was modified.")

    # Return nonzero if expected 5 x 3 experiment/fold combinations are missing.
    expected = {(exp, fold) for exp in EXPERIMENT_ORDER for fold in FOLD_ORDER}
    actual = set(zip(per_fold.get("experiment", []), per_fold.get("fold", [])))
    missing = sorted(expected - actual)
    if missing:
        print("WARNING: expected experiment/fold combinations not found:")
        for exp, fold in missing:
            print(f"  - {exp}/{fold}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
