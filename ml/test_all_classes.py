

import sys
from pathlib import Path

# Add the project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.image_detector_v2 import turmeric_detector_v2

base = PROJECT_ROOT / "dataset" / "Multimodal Dataset for Turmeric Adulteration Detec" / "Image"

classes = ["0%", "1%", "2%", "3%", "5%", "7%", "9%"]

print("\n========== TESTING ALL CLASSES ==========\n")

for category in classes:
    sample_id = "T" + category.replace("%", "") + "S01"
    image_path = base / category / f"{sample_id}.JPG"

    if not image_path.exists():
        print(f"{category}: Image not found")
        continue

    result = turmeric_detector_v2.predict(str(image_path))

    print(
        f"Actual: {category:3} | "
        f"Predicted: {result.get('prediction')}% | "
        f"Status: {result.get('status')}"
    )

print("\n========== TEST COMPLETE ==========")
