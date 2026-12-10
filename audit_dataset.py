
import os
import csv
import hashlib
from pathlib import Path
from collections import defaultdict

try:
    from PIL import Image
except ImportError:
    print("Pillow is missing. Install it using:")
    print("python -m pip install pillow")
    raise SystemExit

# Dataset location
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "dataset_audit"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp"
}

if not DATASET_DIR.exists():
    print("ERROR: Dataset folder not found!")
    print(f"Expected location: {DATASET_DIR}")
    raise SystemExit

OUTPUT_DIR.mkdir(exist_ok=True)

records = []
hash_groups = defaultdict(list)
class_counts = defaultdict(int)
unreadable = []

print("\nScanning dataset. Please wait...\n")

for image_path in DATASET_DIR.rglob("*"):
    if not image_path.is_file():
        continue

    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        continue

    relative_path = image_path.relative_to(DATASET_DIR)
    label = image_path.parent.name

    try:
        file_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()

        with Image.open(image_path) as img:
            width, height = img.size
            image_format = img.format or "Unknown"

        record = {
            "file": image_path.name,
            "relative_path": str(relative_path),
            "folder_label": label,
            "width": width,
            "height": height,
            "format": image_format,
            "size_kb": round(image_path.stat().st_size / 1024, 2),
            "sha256": file_hash
        }

        records.append(record)
        hash_groups[file_hash].append(record)
        class_counts[label] += 1

    except Exception as error:
        unreadable.append({
            "file": str(relative_path),
            "error": str(error)
        })

# Save complete image inventory
inventory_file = OUTPUT_DIR / "image_inventory.csv"

if records:
    with open(inventory_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

# Find duplicate images
duplicate_rows = []
conflicting_groups = 0

for file_hash, group in hash_groups.items():
    if len(group) > 1:
        labels = sorted(set(item["folder_label"] for item in group))

        for item in group:
            duplicate_rows.append({
                "sha256": file_hash,
                "file": item["file"],
                "relative_path": item["relative_path"],
                "folder_label": item["folder_label"],
                "labels_in_duplicate_group": ", ".join(labels),
                "conflicting_labels": len(labels) > 1
            })

        if len(labels) > 1:
            conflicting_groups += 1

duplicate_file = OUTPUT_DIR / "duplicate_report.csv"

with open(duplicate_file, "w", newline="", encoding="utf-8") as f:
    fields = [
        "sha256", "file", "relative_path", "folder_label",
        "labels_in_duplicate_group", "conflicting_labels"
    ]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(duplicate_rows)

# Save class counts
summary_file = OUTPUT_DIR / "class_summary.csv"

with open(summary_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Folder label", "Image count"])

    for label, count in sorted(class_counts.items()):
        writer.writerow([label, count])

# Save unreadable images
unreadable_file = OUTPUT_DIR / "unreadable_images.csv"

with open(unreadable_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["file", "error"])
    writer.writeheader()
    writer.writerows(unreadable)

# Save readable summary
summary_text = OUTPUT_DIR / "audit_summary.txt"

with open(summary_text, "w", encoding="utf-8") as f:
    f.write("FOODSHIELD DATASET AUDIT\n")
    f.write("=======================\n\n")
    f.write(f"Dataset folder: {DATASET_DIR}\n")
    f.write(f"Total readable images: {len(records)}\n")
    f.write(f"Unique image hashes: {len(hash_groups)}\n")
    f.write(f"Duplicate image groups: {sum(1 for g in hash_groups.values() if len(g) > 1)}\n")
    f.write(f"Conflicting-label duplicate groups: {conflicting_groups}\n")
    f.write(f"Unreadable images: {len(unreadable)}\n\n")
    f.write("IMAGES PER FOLDER LABEL\n")
    f.write("-----------------------\n")

    for label, count in sorted(class_counts.items()):
        f.write(f"{label}: {count}\n")

print("========== AUDIT COMPLETE ==========")
print(f"Readable images: {len(records)}")
print(f"Unique image hashes: {len(hash_groups)}")
print(f"Duplicate groups: {sum(1 for g in hash_groups.values() if len(g) > 1)}")
print(f"Conflicting-label groups: {conflicting_groups}")
print(f"Unreadable images: {len(unreadable)}")

print("\nImages per folder label:")
for label, count in sorted(class_counts.items()):
    print(f"  {label}: {count}")

print(f"\nReports saved in: {OUTPUT_DIR}")
print("====================================")
