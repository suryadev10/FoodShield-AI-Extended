
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load original FTIR dataset
file_path = (
    "dataset/Multimodal Dataset for Turmeric Adulteration Detec/"
    "FTIR Spectroscopy/FTIR_Data.csv"
)

print("Loading FTIR dataset...")
df = pd.read_csv(file_path)

# Identify sample ID and target columns
sample_col = next(
    c for c in df.columns
    if "sample" in c.lower() and "id" in c.lower()
)
target_col = next(
    c for c in df.columns
    if c.lower() == "target"
)

# Exclude the duplicate image sample removed in previous experiments
df = df[df[sample_col].astype(str) != "T0S10"].copy()

# Prepare target labels
y = pd.to_numeric(
    df[target_col].astype(str).str.replace("%", "", regex=False),
    errors="coerce"
)

# Prepare FTIR features
X = df.drop(columns=[sample_col, target_col])
X = X.loc[:, ~X.columns.astype(str).str.startswith("Unnamed")]
X = X.apply(pd.to_numeric, errors="coerce")

# Remove invalid rows, if any
valid = y.notna() & X.notna().all(axis=1)
X = X.loc[valid]
y = y.loc[valid].astype(int)

print("Samples:", len(X))
print("FTIR features:", X.shape[1])

# Create a separate stratified test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=123,
    stratify=y
)

print("Training samples:", len(X_train))
print("Test samples:", len(X_test))

results = []

# Compare all features against selected 100 features
for feature_count in ["all", 100]:

    print("\nTesting:", feature_count, "features")

    steps = []

    if feature_count != "all":
        steps.append(
            ("selection", SelectKBest(f_classif, k=feature_count))
        )

    steps.extend([
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            C=1,
            gamma="scale",
            class_weight="balanced"
        ))
    ])

    model = Pipeline(steps)

    # Fit only on training data
    model.fit(X_train, y_train)

    # Evaluate on the held-out test data
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, average="weighted", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, average="weighted", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, average="weighted", zero_division=0
    )

    results.append({
        "Features": feature_count,
        "Accuracy": accuracy * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1_Score": f1 * 100
    })

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")
    print(f"F1 Score: {f1 * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

# Save comparison
results_df = pd.DataFrame(results)
results_df.to_csv(
    "dataset/processed/ftir_reduced_holdout.csv",
    index=False
)

print("\nFINAL COMPARISON")
print(results_df.to_string(index=False))

print("\nSaved: dataset/processed/ftir_reduced_holdout.csv")
print("EXPERIMENT COMPLETED!")
