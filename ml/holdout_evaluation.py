
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_DIR / "dataset" /
    "Multimodal Dataset for Turmeric Adulteration Detec"
)

DATA_FILE = (
    PROJECT_DIR / "dataset" / "processed" /
    "turmeric_multimodal.csv"
)

IMAGE_FILE = (
    DATASET_DIR / "Image" /
    "EfficientNetB0_Image_Features" /
    "EfficientNetB0_Image_Features.csv"
)

FTIR_FILE = (
    DATASET_DIR / "FTIR Spectroscopy" /
    "FTIR_Data.csv"
)

COLOR_FILE = (
    DATASET_DIR / "Color Measurement" /
    "Hunter_Lab_colorimeter.csv"
)

OUTPUT_DIR = PROJECT_DIR / "dataset" / "processed"


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_FILE)

image_source = pd.read_csv(IMAGE_FILE, nrows=0)
ftir_source = pd.read_csv(FTIR_FILE, nrows=0)
color_source = pd.read_csv(COLOR_FILE, nrows=0)

image_cols = [
    c for c in image_source.columns
    if str(c).startswith("Feature_")
]

ftir_cols = [
    c for c in ftir_source.columns
    if c not in ["Sample ID", "Sample_ID", "Target"]
    and not str(c).startswith("Unnamed:")
]

color_original = [
    c for c in color_source.columns
    if c not in ["Sample_ID", "Sample ID", "Target"]
    and not str(c).startswith("Unnamed:")
]

ftir_names = set(ftir_cols)

color_cols = [
    c + "_color" if c in ftir_names else c
    for c in color_original
]

feature_groups = {
    "Image": image_cols,
    "FTIR": ftir_cols,
    "Colour": color_cols
}

expected = {
    "Image": 1280,
    "FTIR": 2522,
    "Colour": 46
}

for name, cols in feature_groups.items():

    if len(cols) != expected[name]:
        raise ValueError(
            f"{name} feature count incorrect: {len(cols)}"
        )

    missing = [c for c in cols if c not in df.columns]

    if missing:
        raise ValueError(
            f"Missing columns in {name}: {missing[:10]}"
        )

if df["Sample_ID"].duplicated().any():
    raise ValueError("Duplicate sample IDs found.")

if df.isnull().sum().sum() > 0:
    raise ValueError("Missing values found.")

y = df["Target"].astype(int)

print("Samples:", len(df))
print("Features:", sum(len(x) for x in feature_groups.values()))


# ==========================================
# 3. TRAIN-TEST SPLIT
# ==========================================

X_train_ids, X_test_ids, y_train, y_test = train_test_split(
    df["Sample_ID"],
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

train_df = df.set_index("Sample_ID").loc[X_train_ids]
test_df = df.set_index("Sample_ID").loc[X_test_ids]

print("\nTraining samples:", len(train_df))
print("Testing samples:", len(test_df))

print("\nTest class distribution:")
print(y_test.value_counts().sort_index())


# ==========================================
# 4. DEFINE EXPERIMENTS
# ==========================================

experiments = {
    "Image Only": ["Image"],
    "FTIR Only": ["FTIR"],
    "Colour Only": ["Colour"],
    "Multimodal Fusion": ["Image", "FTIR", "Colour"]
}


# ==========================================
# 5. EVALUATION
# ==========================================

results = []
prediction_results = []

for model_name, modalities in experiments.items():

    print("\n" + "=" * 60)
    print("Evaluating:", model_name)

    columns = []

    transformers = []
    weights = {}

    for modality in modalities:

        cols = feature_groups[modality]
        columns.extend(cols)

        transformers.append(
            (modality, StandardScaler(), cols)
        )

        weights[modality] = 1 / (len(cols) ** 0.5)

    if len(modalities) == 1:

        model = Pipeline([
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

    else:

        preprocessor = ColumnTransformer(
            transformers=transformers,
            transformer_weights=weights
        )

        model = Pipeline([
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

    X_train = train_df[columns].apply(
        pd.to_numeric, errors="raise"
    )

    X_test = test_df[columns].apply(
        pd.to_numeric, errors="raise"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions) * 100
    precision = precision_score(
        y_test, predictions, average="macro"
    ) * 100
    recall = recall_score(
        y_test, predictions, average="macro"
    ) * 100
    f1 = f1_score(
        y_test, predictions, average="macro"
    ) * 100

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    for sample_id, actual, predicted in zip(
        X_test_ids, y_test, predictions
    ):
        prediction_results.append({
            "Sample_ID": sample_id,
            "Model": model_name,
            "Actual": actual,
            "Predicted": predicted,
            "Correct": actual == predicted
        })

    print(f"Accuracy:  {accuracy:.2f}%")
    print(f"Precision: {precision:.2f}%")
    print(f"Recall:    {recall:.2f}%")
    print(f"F1 Score:  {f1:.2f}%")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))


# ==========================================
# 6. SAVE RESULTS
# ==========================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

results_df = pd.DataFrame(results)
predictions_df = pd.DataFrame(prediction_results)

results_df.to_csv(
    OUTPUT_DIR / "holdout_model_comparison.csv",
    index=False
)

predictions_df.to_csv(
    OUTPUT_DIR / "holdout_predictions.csv",
    index=False
)


# ==========================================
# 7. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("HOLDOUT MODEL COMPARISON")
print("=" * 65)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.2f}%".format,
            "Precision": "{:.2f}%".format,
            "Recall": "{:.2f}%".format,
            "F1 Score": "{:.2f}%".format
        }
    )
)

print("\nReports saved in:")
print(OUTPUT_DIR)

print("\nHOLDOUT EVALUATION COMPLETED!")
