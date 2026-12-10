
from pathlib import Path

import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Locate dataset
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_DIR
    / "dataset"
    / "Multimodal Dataset for Turmeric Adulteration Detec"
    / "Image"
    / "EfficientNetB0_Image_Features"
    / "EfficientNetB0_Image_Features.csv"
)

print("Loading dataset...")

data = pd.read_csv(DATASET_PATH)

# Remove the duplicate image identified in our audit
data = data[data["Sample_ID"] != "T0S10"].copy()

X = data.drop(columns=["Sample_ID", "Target"])
y = data["Target"]

# Build the same model pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight="balanced"
    ))
])

# Five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nRunning 5-fold cross-validation...")

results = cross_validate(
    model,
    X,
    y,
    cv=cv,
    scoring={
        "accuracy": "accuracy",
        "precision": "precision_macro",
        "recall": "recall_macro",
        "f1": "f1_macro"
    },
    n_jobs=-1
)

print("\n========== CROSS-VALIDATION RESULTS ==========")

for metric in ["accuracy", "precision", "recall", "f1"]:
    scores = results[f"test_{metric}"]
    print(
        f"{metric.capitalize()}: "
        f"{scores.mean() * 100:.2f}% "
        f"(+/- {scores.std() * 100:.2f}%)"
    )

print("\nIndividual fold accuracies:")
for i, score in enumerate(results["test_accuracy"], start=1):
    print(f"Fold {i}: {score * 100:.2f}%")

print("\nEvaluation completed!")
