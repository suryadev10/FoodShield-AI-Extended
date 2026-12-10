
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from tqdm import tqdm

# Project paths
DATASET_DIR = Path(
    "dataset/Multimodal Dataset for Turmeric Adulteration Detec/Image"
)

OUTPUT_FILE = DATASET_DIR / "extracted_image_features.csv"

# Image categories
CLASSES = ["0%", "1%", "2%", "3%", "5%", "7%", "9%"]

# Load EfficientNetB0 once
print("Loading EfficientNetB0...")

model = tf.keras.applications.EfficientNetB0(
    weights="imagenet",
    include_top=False,
    pooling="avg"
)

print("Model loaded successfully.")

features = []
sample_ids = []
targets = []

# Process every image
for category in CLASSES:
    folder = DATASET_DIR / category
    target = int(category.replace("%", ""))

    image_files = sorted(
        list(folder.glob("*.jpg")) +
        list(folder.glob("*.jpeg")) +
        list(folder.glob("*.png"))
    )

    print(f"\nProcessing {category}: {len(image_files)} images")

    for image_path in tqdm(image_files):
        try:
            image = Image.open(image_path).convert("RGB")
            image = image.resize((224, 224))

            image_array = np.asarray(image, dtype=np.float32)
            image_array = np.expand_dims(image_array, axis=0)

            feature_vector = model.predict(
                image_array,
                verbose=0
            )[0]

            if not np.isfinite(feature_vector).all():
                raise ValueError("Invalid feature values")

            features.append(feature_vector)
            sample_ids.append(image_path.stem)
            targets.append(target)

        except Exception as error:
            print(f"\nError processing {image_path}: {error}")

# Save extracted features
if not features:
    raise RuntimeError("No image features were extracted.")

feature_array = np.asarray(features)

columns = [
    f"Feature_{i + 1}"
    for i in range(feature_array.shape[1])
]

df = pd.DataFrame(feature_array, columns=columns)
df.insert(0, "Sample_ID", sample_ids)
df["Target"] = targets

df.to_csv(OUTPUT_FILE, index=False)

print("\n========== EXTRACTION COMPLETE ==========")
print("Images processed:", len(df))
print("Feature count:", len(columns))
print("Dataset shape:", df.shape)
print("Saved to:", OUTPUT_FILE)
