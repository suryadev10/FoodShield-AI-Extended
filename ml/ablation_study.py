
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

DATA_FILE = PROJECT_DIR / "dataset" / "processed" / "turmeric_multimodal.csv"

IMAGE_FILE = DATASET_DIR / "Image" / "EfficientNetB0_Image_Features" / "EfficientNetB0_Image_Features.csv"

FTIR_FILE = DATASET_DIR / "FTIR Spectroscopy" / "FTIR_Data.csv"

COLOR_FILE = DATASET_DIR / "Color Measurement" / "Hunter_Lab_colorimeter.csv"

OUTPUT_DIR = PROJECT_DIR / "dataset" / "processed"

SUMMARY_FILE = OUTPUT_DIR / "ablation_study.csv"
FOLDS_FILE = OUTPUT_DIR / "ablation_study_folds.csv"


# ==========================================
# 2. LOAD DATASETS
# ==========================================

print("\nLoading datasets...")

df = pd.read_csv(DATA_FILE)

image_source = pd.read_csv(IMAGE_FILE, nrows=0)
ftir_source = pd.read_csv(FTIR_FILE, nrows=0)
color_source = pd.read_csv(COLOR_FILE, nrows=0)

print("Dataset shape:", df.shape)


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

ftir_names = set(ftir_columns)

color_columns = [
    col + "_color" if col in ftir_names else col
    for col in color_original_columns
]


# ==========================================
# 4. VALIDATE FEATURES
# ==========================================

feature_groups = {
    "Image": image_columns,
    "FTIR": ftir_columns,
    "Colour": color_columns
}

expected_counts = {
    "Image": 1280,
    "FTIR": 2522,
    "Colour": 46
}

for name, columns in feature_groups.items():

    print(f"{name}: {len(columns)} features")

    if len(columns) != expected_counts[name]:
        raise ValueError(
            f"Incorrect {name} feature count: {len(columns)}"
        )

    missing = [
        col for col in columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing {name} columns: {missing[:10]}"
        )


# ==========================================
# 5. DATA QUALITY CHECKS
# ==========================================

if df["Sample_ID"].duplicated().any():
    raise ValueError("Duplicate sample IDs found.")

if df.isnull().sum().sum() > 0:
    raise ValueError("Missing values found.")

y = df["Target"].astype(int)

if y.nunique() != 7:
    raise ValueError("Expected seven classes.")

print("\nData quality checks passed.")


# ==========================================
# 6. DEFINE ABLATION EXPERIMENTS
# ==========================================

experiments = {
    "FTIR Only": ["FTIR"],
    "Image + Colour": ["Image", "Colour"],
    "Image + FTIR": ["Image", "FTIR"],
    "FTIR + Colour": ["FTIR", "Colour"],
    "Image + FTIR + Colour": ["Image", "FTIR", "Colour"]
}


# ==========================================
# 7. CROSS-VALIDATION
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
# 8. RUN ABLATION EXPERIMENTS
# ==========================================

fold_results = []

for experiment_name, modalities in experiments.items():

    print("\n" + "=" * 60)
    print("Experiment:", experiment_name)

    transformers = []
    all_columns = []

    for modality in modalities:

        columns = feature_groups[modality]
        all_columns.extend(columns)

        transformers.append(
            (modality, StandardScaler(), columns)
        )

    X = df[all_columns].apply(
        pd.to_numeric,
        errors="raise"
    )

    # Give each modality equal total feature-block weight.
    weights = {
        modality: 1 / np.sqrt(len(feature_groups[modality]))
        for modality in modalities
    }

    preprocessor = ColumnTransformer(
        transformers=transformers,
        transformer_weights=weights
    )

    pipeline = Pipeline([
        ("features", preprocessor),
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
            "Experiment": experiment_name,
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
# 9. SAVE FOLD RESULTS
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
# 10. GENERATE SUMMARY
# ==========================================

summary_df = (
    fold_df
    .groupby("Experiment", sort=False)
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
# 11. DISPLAY FINAL RESULTS
# ==========================================

print("\n" + "=" * 75)
print("FINAL ABLATION STUDY RESULTS")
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

print("\nABLATION STUDY COMPLETED!")
