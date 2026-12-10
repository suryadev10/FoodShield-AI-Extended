
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_DIR
    / "dataset"
    / "processed"
    / "turmeric_multimodal.csv"
)

FTIR_FILE = (
    PROJECT_DIR
    / "dataset"
    / "Multimodal Dataset for Turmeric Adulteration Detec"
    / "FTIR Spectroscopy"
    / "FTIR_Data.csv"
)

OUTPUT_FILE = (
    PROJECT_DIR
    / "dataset"
    / "processed"
    / "ftir_feature_experiment.csv"
)

print("\nLoading dataset...")

df = pd.read_csv(DATA_FILE)
headers = pd.read_csv(FTIR_FILE, nrows=0).columns

columns = [
    col for col in headers
    if col not in ["Sample ID", "Sample_ID", "Target"]
    and not str(col).startswith("Unnamed:")
]

X = df[columns].apply(pd.to_numeric, errors="raise")
y = df["Target"].astype(int)

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=5,
    random_state=42
)

results = []

for k in [10, 25, 50, 100, "all"]:

    print(f"\nTesting {k} features...")

    selector = (
        "passthrough"
        if k == "all"
        else SelectKBest(score_func=f_classif, k=k)
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("selection", selector),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced"
        ))
    ])

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=["accuracy", "f1_macro"],
        n_jobs=1,
        error_score="raise"
    )

    accuracy = scores["test_accuracy"] * 100
    f1 = scores["test_f1_macro"] * 100

    results.append({
        "Features": str(k),
        "Accuracy": accuracy.mean(),
        "Accuracy_Std": accuracy.std(ddof=1),
        "F1_Score": f1.mean(),
        "F1_Std": f1.std(ddof=1)
    })

    print(f"Accuracy: {accuracy.mean():.2f}%")
    print(f"F1 Score: {f1.mean():.2f}%")

result_df = pd.DataFrame(results)
result_df.to_csv(OUTPUT_FILE, index=False)

print("\nFINAL FEATURE EXPERIMENT")
print(result_df.round(2).to_string(index=False))

print("\nSaved:", OUTPUT_FILE)
print("\nEXPERIMENT COMPLETED!")
