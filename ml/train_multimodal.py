
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.compose import ColumnTransformer


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_DIR
    / "dataset"
    / "Multimodal Dataset for Turmeric Adulteration Detec"
)

DATA_FILE = (
    PROJECT_DIR
    / "dataset"
    / "processed"
    / "turmeric_multimodal.csv"
)

IMAGE_FILE = (
    DATASET_DIR
    / "Image"
    / "EfficientNetB0_Image_Features"
    / "EfficientNetB0_Image_Features.csv"
)

FTIR_FILE = (
    DATASET_DIR
    / "FTIR Spectroscopy"
    / "FTIR_Data.csv"
)

COLOR_FILE = (
    DATASET_DIR
    / "Color Measurement"
    / "Hunter_Lab_colorimeter.csv"
)

OUTPUT_DIR = PROJECT_DIR / "dataset" / "processed"

SUMMARY_FILE = OUTPUT_DIR / "model_comparison.csv"
FOLDS_FILE = OUTPUT_DIR / "model_comparison_folds.csv"


# ==========================================
# 2. LOAD DATASETS
# ==========================================

print("\nLoading datasets...")

df = pd.read_csv(DATA_FILE)

image_source = pd.read_csv(IMAGE_FILE, nrows=0)
ftir_source = pd.read_csv(FTIR_FILE, nrows=0)
color_source = pd.read_csv(COLOR_FILE, nrows=0)

print("Combined dataset:", df.shape)


# ==========================================
# 3. IDENTIFY FEATURE GROUPS
# ==========================================

image_columns = [
    col for col in image_source.columns
    if str(col).startswith("Feature_")
]

ftir_columns = [
    col for col in ftir_source.columns
    if col not in ["Sample ID", "Sample_ID", "Target"]
    and not str(col).startswith("Unnamed:")
]

color_original_columns = [
    col for col in color_source.columns
    if col not in ["Sample_ID", "Sample ID", "Target"]
    and not str(col).startswith("Unnamed:")
]

# Colour features that share names with FTIR features
# receive the "_color" suffix in the combined dataset.

ftir_names = set(ftir_columns)

color_columns = [
    col + "_color" if col in ftir_names else col
    for col in color_original_columns
]


# ==========================================
# 4. VALIDATE FEATURE COUNTS
# ==========================================

feature_groups = {
    "Image": image_columns,
    "FTIR": ftir_columns,
    "Colour": color_columns
}

print("\nFeature counts:")

for name, columns in feature_groups.items():
    print(f"{name}: {len(columns)}")

expected_counts = {
    "Image": 1280,
    "FTIR": 2522,
    "Colour": 46
}

for name, columns in feature_groups.items():

    if len(columns) != expected_counts[name]:
        raise ValueError(
            f"{name}: expected {expected_counts[name]} features, "
            f"found {len(columns)}"
        )

    missing = [
        col for col in columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing {name} columns: {missing[:10]}"
        )

total_features = sum(
    len(columns) for columns in feature_groups.values()
)

assert total_features == 3848

print("\nAll feature groups validated.")


# ==========================================
# 5. DATA QUALITY CHECKS
# ==========================================

if df["Sample_ID"].duplicated().any():
    raise ValueError("Duplicate Sample_ID values found.")

if df.isnull().sum().sum() > 0:
    raise ValueError("Missing values found.")

if not df["Target"].notna().all():
    raise ValueError("Missing target labels found.")

if df["Target"].nunique() != 7:
    raise ValueError("Expected seven adulteration classes.")

y = df["Target"].astype(int)

print("\nData quality checks passed.")
print("Samples:", len(df))
print("Classes:", sorted(y.unique()))


# ==========================================
# 6. DEFINE MODEL INPUTS
# ==========================================

model_inputs = {
    "Image Only": image_columns,
    "FTIR Only": ftir_columns,
    "Colour Only": color_columns
}


# ==========================================
# 7. CROSS-VALIDATION SETTINGS
# ==========================================

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=5,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision_macro",
    "recall": "recall_macro",
    "f1": "f1_macro"
}


# ==========================================
# 8. MODEL EVALUATION
# ==========================================

fold_results = []

print("\nStarting model comparison...")
print("Validation: 5 folds x 5 repetitions")
print("Total evaluations per model: 25")


for model_name, columns in model_inputs.items():

    print("\n" + "=" * 60)
    print("Evaluating:", model_name)
    print("Features:", len(columns))

    X = df[columns].apply(
        pd.to_numeric,
        errors="raise"
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced"
            )
        )
    ])

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise"
    )

    for fold in range(len(scores["test_accuracy"])):

        fold_results.append({
            "Model": model_name,
            "Fold": fold + 1,
            "Accuracy": scores["test_accuracy"][fold] * 100,
            "Precision": scores["test_precision"][fold] * 100,
            "Recall": scores["test_recall"][fold] * 100,
            "F1 Score": scores["test_f1"][fold] * 100
        })

    print(
        f"Accuracy: {scores['test_accuracy'].mean() * 100:.2f}%"
    )


# ==========================================
# 9. MULTIMODAL FUSION
# ==========================================

print("\n" + "=" * 60)
print("Evaluating: Multimodal Fusion")

all_columns = (
    image_columns
    + ftir_columns
    + color_columns
)

X_multi = df[all_columns].apply(
    pd.to_numeric,
    errors="raise"
)

# Scale each modality independently.
# Weight each block by 1/sqrt(feature count)
# to reduce domination by larger feature groups.

fusion_preprocessor = ColumnTransformer(
    transformers=[
        ("image", StandardScaler(), image_columns),
        ("ftir", StandardScaler(), ftir_columns),
        ("colour", StandardScaler(), color_columns)
    ],
    transformer_weights={
        "image": 1 / np.sqrt(len(image_columns)),
        "ftir": 1 / np.sqrt(len(ftir_columns)),
        "colour": 1 / np.sqrt(len(color_columns))
    }
)

fusion_pipeline = Pipeline([
    ("fusion", fusion_preprocessor),
    (
        "classifier",
        SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced"
        )
    )
])

fusion_scores = cross_validate(
    fusion_pipeline,
    X_multi,
    y,
    cv=cv,
    scoring=scoring,
    n_jobs=1,
    error_score="raise"
)

for fold in range(len(fusion_scores["test_accuracy"])):

    fold_results.append({
        "Model": "Multimodal Fusion",
        "Fold": fold + 1,
        "Accuracy": fusion_scores["test_accuracy"][fold] * 100,
        "Precision": fusion_scores["test_precision"][fold] * 100,
        "Recall": fusion_scores["test_recall"][fold] * 100,
        "F1 Score": fusion_scores["test_f1"][fold] * 100
    })

print(
    f"Fusion accuracy: "
    f"{fusion_scores['test_accuracy'].mean() * 100:.2f}%"
)


# ==========================================
# 10. SAVE INDIVIDUAL FOLD RESULTS
# ==========================================

fold_df = pd.DataFrame(fold_results)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

fold_df.to_csv(
    FOLDS_FILE,
    index=False
)


# ==========================================
# 11. CALCULATE SUMMARY STATISTICS
# ==========================================

summary_df = (
    fold_df
    .groupby("Model", sort=False)
    .agg(
        Accuracy=("Accuracy", "mean"),
        Accuracy_Std=("Accuracy", "std"),
        Precision=("Precision", "mean"),
        Recall=("Recall", "mean"),
        F1_Score=("F1 Score", "mean"),
        F1_Std=("F1 Score", "std")
    )
    .reset_index()
)

summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)


# ==========================================
# 12. DISPLAY FINAL COMPARISON
# ==========================================

print("\n" + "=" * 75)
print("FINAL MODEL COMPARISON")
print("=" * 75)

display_df = summary_df.rename(
    columns={
        "Accuracy_Std": "Accuracy Std",
        "F1_Score": "F1 Score",
        "F1_Std": "F1 Std"
    }
)

print(
    display_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.2f}%".format,
            "Accuracy Std": "{:.2f}%".format,
            "Precision": "{:.2f}%".format,
            "Recall": "{:.2f}%".format,
            "F1 Score": "{:.2f}%".format,
            "F1 Std": "{:.2f}%".format
        }
    )
)

print("\nReports saved:")
print(SUMMARY_FILE)
print(FOLDS_FILE)

print("\nALL MODEL EVALUATIONS COMPLETED!")
