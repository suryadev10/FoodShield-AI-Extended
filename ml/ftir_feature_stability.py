
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif

# Project paths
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
    / "ftir_feature_stability.csv"
)

# Load data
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

print("Samples:", len(X))
print("FTIR features:", len(columns))

# Cross-validation
cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=5,
    random_state=42
)

# Count how often each feature is selected
selection_counts = np.zeros(len(columns), dtype=int)

print("\nStarting feature stability analysis...")
print("Selecting top 100 features in each training fold.")

for fold_number, (train_index, test_index) in enumerate(
    cv.split(X, y), start=1
):

    X_train = X.iloc[train_index]
    y_train = y.iloc[train_index]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    selector = SelectKBest(
        score_func=f_classif,
        k=100
    )

    selector.fit(X_train_scaled, y_train)

    selected = selector.get_support()
    selection_counts += selected.astype(int)

    print(f"Completed fold {fold_number}/25")

# Calculate selection frequency
stability_df = pd.DataFrame({
    "FTIR_Feature": columns,
    "Times_Selected": selection_counts,
    "Selection_Percentage": selection_counts / 25 * 100
})

stability_df = stability_df.sort_values(
    "Times_Selected",
    ascending=False
).reset_index(drop=True)

# Save results
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
stability_df.to_csv(OUTPUT_FILE, index=False)

# Display results
print("\n" + "=" * 60)
print("FTIR FEATURE SELECTION STABILITY")
print("=" * 60)

print("\nTOP 30 MOST CONSISTENT FEATURES:")
print(stability_df.head(30).to_string(index=False))

print("\nSTABILITY SUMMARY:")
print(
    "Selected in all 25 folds:",
    int((stability_df["Times_Selected"] == 25).sum())
)

print(
    "Selected in at least 20 folds:",
    int((stability_df["Times_Selected"] >= 20).sum())
)

print(
    "Selected in at least 15 folds:",
    int((stability_df["Times_Selected"] >= 15).sum())
)

print("\nSaved:", OUTPUT_FILE)
print("\nFEATURE STABILITY ANALYSIS COMPLETED!")
