
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Paths
DATASET_FILE = Path(
    "dataset/Multimodal Dataset for Turmeric Adulteration Detec/Image/extracted_image_features.csv"
)

MODEL_FILE = Path("ml/models/turmeric_adulteration_svm_v2.joblib")

# Load dataset
print("Loading extracted image features...")

df = pd.read_csv(DATASET_FILE)

X = df.drop(columns=["Sample_ID", "Target"])
y = df["Target"]

print("Dataset shape:", df.shape)
print("Feature count:", X.shape[1])

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Create model pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        kernel="rbf",
        C=1,
        gamma="scale",
        class_weight="balanced"
    ))
])

# Train
print("\nTraining SVM model...")
model.fit(X_train, y_train)

# Evaluate
print("\nEvaluating model...")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n========== MODEL RESULTS ==========")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2, 3, 5, 7, 9],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1, 2, 3, 5, 7, 9]
))

# Save model
MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_FILE)

print("\nModel saved successfully!")
print("Location:", MODEL_FILE)
