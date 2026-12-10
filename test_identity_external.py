import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import tensorflow as tf

BASE = Path("dataset/identity_external_test")
MODEL_PATH = "ml/models/turmeric_identity_best.keras"

model = tf.keras.models.load_model(MODEL_PATH)

results = []
summary = defaultdict(list)

for folder in sorted(BASE.iterdir()):
    if not folder.is_dir():
        continue

    expected = 1 if folder.name == "turmeric" else 0

    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue

        image = tf.keras.utils.load_img(path, target_size=(224, 224))
        image = tf.keras.utils.img_to_array(image)
        probability = float(model.predict(np.expand_dims(image, 0), verbose=0)[0][0])

        predicted = 1 if probability >= 0.5 else 0
        correct = predicted == expected

        summary[folder.name].append(correct)
        results.append({
            "category": folder.name,
            "filename": path.name,
            "turmeric_probability": round(probability, 4),
            "prediction": "TURMERIC" if predicted else "NOT_TURMERIC",
            "expected": "TURMERIC" if expected else "NOT_TURMERIC",
            "correct": correct
        })

        print(
            f"{folder.name:15} {path.name:20} "
            f"Probability={probability:.4f} "
            f"Prediction={results[-1]['prediction']} "
            f"{'CORRECT' if correct else 'WRONG'}"
        )

output = BASE / "external_test_results.csv"

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\n========== EXTERNAL TEST SUMMARY ==========")
for category, values in summary.items():
    print(f"{category:15}: {sum(values)}/{len(values)} correct")

total_correct = sum(sum(v) for v in summary.values())
total = sum(len(v) for v in summary.values())

print(f"\nOverall: {total_correct}/{total}")
print(f"Accuracy: {total_correct / total * 100:.2f}%")
print("Saved:", output)
