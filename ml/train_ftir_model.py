

import os
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

# ==========================================
# 1. FILE PATHS
# ==========================================

DATA_PATH = (
    "dataset/Multimodal Dataset for Turmeric Adulteration Detec/"
    "FTIR Spectroscopy/FTIR_Data.csv"
)

MODEL_DIR = "ml/models"
MODEL_PATH = os.path.join(MODEL_DIR, "turmeric_ftir_svm.joblib")

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("Loading FTIR dataset...")

df = pd.read_csv(DATA_PATH)

# Remove completely empty columns
df = df.dropna(axis=1, how="all")

target_col = "Target"
sample_col = "Sample ID"

if target_col not in df.columns:
    raise ValueError("Target column not found.")

if sample_col not in df.columns:
    raise ValueError("Sample ID column not found.")

# ==========================================
# 3. PREPARE FEATURES AND TARGET
# ==========================================

print("Preparing FTIR features...")

X = df.drop(columns=[target_col, sample_col])

# Convert spectral values into numeric values
X = X.apply(pd.to_numeric, errors="raise")

# Convert labels such as 0%, 1%, 2% into integers
y = (
    df[target_col]
    .astype(str)
    .str.replace("%", "", regex=False)
    .str.strip()
    .astype(int)
)

# Validate data
if X.isna().any().any():
    raise ValueError("Missing values found in FTIR features.")

if y.isna().any():
    raise ValueError("Missing target labels found.")

if X.shape[1] != 2522:
    raise ValueError(
        f"Expected 2522 FTIR features, found {X.shape[1]}"
    )

print("\nDataset shape:", X.shape)

print("\nClass distribution:")
print(y.value_counts().sort_index())

# ==========================================
# 4. BUILD FTIR MODEL
# ==========================================

print("\nBuilding FTIR model...")

model = Pipeline([
    (
        "feature_selection",
        SelectKBest(score_func=f_classif, k=100)
    ),
    (
        "scaler",
        StandardScaler()
    ),
    (
        "classifier",
        SVC(
            kernel="rbf",
            C=1,
            gamma="scale",
            class_weight="balanced"
        )
    )
])

# ==========================================
# 5. CROSS-VALIDATION
# ==========================================

print("\nEvaluating FTIR model...")

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=5,
    random_state=42
)

scores = cross_validate(
    model,
    X,
    y,
    cv=cv,
    scoring=[
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro"
    ],
    n_jobs=-1
)

print("\n========== FTIR MODEL RESULTS ==========")

print(
    f"Accuracy:  "
    f"{scores['test_accuracy'].mean() * 100:.2f}%"
)

print(
    f"Precision: "
    f"{scores['test_precision_macro'].mean() * 100:.2f}%"
)

print(
    f"Recall:    "
    f"{scores['test_recall_macro'].mean() * 100:.2f}%"
)

print(
    f"F1-score:  "
    f"{scores['test_f1_macro'].mean() * 100:.2f}%"
)

print("========================================")

# ==========================================
# 6. TRAIN FINAL MODEL
# ==========================================

print("\nTraining final FTIR model on all samples...")

model.fit(X, y)

# ==========================================
# 7. SAVE MODEL
# ==========================================

os.makedirs(MODEL_DIR, exist_ok=True)

model_package = {
    "model": model,
    "feature_names": list(X.columns),
    "classes": list(model.classes_)
}

joblib.dump(model_package, MODEL_PATH)

print("\n========== MODEL SAVED ==========")
print("Model location:", MODEL_PATH)
print("Number of FTIR features:", len(X.columns))
print("Selected features:", 100)
print("Classes:", model.classes_)
print("=================================")

print("\nFTIR training completed successfully!")
