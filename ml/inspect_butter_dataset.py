"""
Dataset inspection and quality-audit tool for the independent Butter category.

Inspects dataset/butter/ and reports:
  - Total genuine samples & per-class counts
  - Exact duplicate images (SHA-256)
  - Near-duplicate images (64-bit perceptual difference hash)
  - Corrupted or unreadable image files
  - Image dimension statistics
  - Class imbalance ratio
  - Provenance / batch-grouping audit if metadata/samples.csv is present

Writes:
  - dataset/butter/metadata/inspection_report.json
  - dataset/butter/metadata/inspection_report.md
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset" / "butter"
NON_CLASS_DIRS = {"raw", "processed", "metadata", "ftir"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _dhash(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return f"{value:016x}"


def _load_metadata(metadata_csv):
    if not metadata_csv.exists():
        return {}
    rows = {}
    with open(metadata_csv, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row.get("filename") or "").strip()
            if key:
                rows[key] = row
    return rows


def inspect_butter_dataset(dataset_dir=DEFAULT_DATASET_DIR):
    dataset_dir = Path(dataset_dir)
    metadata_dir = dataset_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    metadata_map = _load_metadata(metadata_dir / "samples.csv")

    class_counts = {}
    corrupted_files = []
    sha_map = {}
    dhash_map = {}
    widths = []
    heights = []
    batch_classes = {}
    missing_metadata = []
    total_files = 0

    class_dirs = sorted(
        p for p in dataset_dir.iterdir()
        if p.is_dir() and p.name not in NON_CLASS_DIRS
    )

    for class_dir in class_dirs:
        label = class_dir.name.strip().lower().replace(" ", "_")
        class_counts[label] = 0
        for img_path in sorted(class_dir.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            total_files += 1
            rel_path = str(img_path.relative_to(dataset_dir)).replace("\\", "/")

            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                corrupted_files.append(rel_path)
                continue

            class_counts[label] += 1
            h, w = img.shape[:2]
            heights.append(h)
            widths.append(w)

            digest = _sha256(img_path)
            sha_map.setdefault(digest, []).append(rel_path)

            phash = _dhash(img)
            dhash_map.setdefault(phash, []).append(rel_path)

            meta = metadata_map.get(rel_path) or metadata_map.get(img_path.name)
            if metadata_map and not meta:
                missing_metadata.append(rel_path)
            if meta and meta.get("batch_id"):
                batch_classes.setdefault(meta["batch_id"], set()).add(label)

    exact_duplicates = [paths for paths in sha_map.values() if len(paths) > 1]
    near_duplicates = [paths for paths in dhash_map.values() if len(paths) > 1]
    non_zero_counts = [c for c in class_counts.values() if c > 0]
    imbalance_ratio = (
        round(max(non_zero_counts) / min(non_zero_counts), 3)
        if len(non_zero_counts) >= 2
        else None
    )

    report = {
        "dataset_dir": str(dataset_dir),
        "total_candidate_images": total_files,
        "valid_images": sum(class_counts.values()),
        "corrupted_count": len(corrupted_files),
        "corrupted_files": corrupted_files,
        "class_counts": class_counts,
        "class_imbalance_ratio": imbalance_ratio,
        "exact_duplicate_groups": exact_duplicates,
        "near_duplicate_groups": near_duplicates,
        "image_dimensions": {
            "width_min": int(min(widths)) if widths else None,
            "width_median": int(np.median(widths)) if widths else None,
            "width_max": int(max(widths)) if widths else None,
            "height_min": int(min(heights)) if heights else None,
            "height_median": int(np.median(heights)) if heights else None,
            "height_max": int(max(heights)) if heights else None,
        },
        "metadata_rows_loaded": len(metadata_map),
        "images_missing_metadata": missing_metadata,
        "unique_batches": len(batch_classes),
        "ready_for_training": (
            len(non_zero_counts) >= 2 and min(non_zero_counts) >= 10
        ),
    }

    json_path = metadata_dir / "inspection_report.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    md_lines = [
        "# Butter Dataset Visual & Quality Inspection Report",
        "",
        f"- **Dataset Directory:** `{dataset_dir}`",
        f"- **Total Candidate Images:** {report['total_candidate_images']}",
        f"- **Valid Readable Images:** {report['valid_images']}",
        f"- **Corrupted Images:** {report['corrupted_count']}",
        f"- **Exact Duplicate Groups (SHA-256):** {len(exact_duplicates)}",
        f"- **Near-Duplicate Groups (dHash):** {len(near_duplicates)}",
        f"- **Class Imbalance Ratio:** {imbalance_ratio if imbalance_ratio is not None else 'N/A'}",
        f"- **Metadata Rows (`metadata/samples.csv`):** {report['metadata_rows_loaded']}",
        f"- **Ready for Model Training (>=2 classes, >=10 samples/class):** {'Yes' if report['ready_for_training'] else 'No (awaiting genuine labelled butter images)'}",
        "",
        "## Class Distribution",
        "",
        "| Class | Valid Samples |",
        "|---|---:|",
    ]
    for cls, count in class_counts.items():
        md_lines.append(f"| `{cls}` | {count} |")

    md_path = metadata_dir / "inspection_report.md"
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_lines) + "\n")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect and audit the Butter dataset.")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    args = parser.parse_args()
    result = inspect_butter_dataset(args.dataset_dir)
    print(json.dumps(result, indent=2))
