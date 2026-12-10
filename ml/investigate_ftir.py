
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_DIR
    / "dataset"
    / "processed"
    / "turmeric_multimodal.csv"
)

print("\nLoading dataset...")
df = pd.read_csv(DATA_FILE)

# Identify FTIR columns
ftir_file = (
    PROJECT_DIR
    / "dataset"
    / "Multimodal Dataset for Turmeric Adulteration Detec"
    / "FTIR Spectroscopy"
    / "FTIR_Data.csv"
)

ftir_headers = pd.read_csv(ftir_file, nrows=0).columns

ftir_columns = [
    col for col in ftir_headers
    if col not in ["Sample ID", "Sample_ID", "Target"]
    and not str(col).startswith("Unnamed:")
]

print("FTIR features:", len(ftir_columns))

X = df[ftir_columns].apply(pd.to_numeric, errors="raise")
y = df["Target"].astype(float)

# Calculate correlation with adulteration concentration
correlations = X.corrwith(y).abs().sort_values(ascending=False)

print("\nTOP 20 FTIR FEATURES CORRELATED WITH TARGET")
print(correlations.head(20).to_string())

# Check constant features
constant_features = [
    col for col in X.columns
    if X[col].nunique() <= 1
]

print("\nConstant FTIR features:", len(constant_features))

# Check feature values across classes
print("\nMEAN FTIR FEATURE VARIATION BY CLASS")

top_features = correlations.head(5).index.tolist()

for feature in top_features:
    print(f"\nFeature: {feature}")
    print(
        df.groupby("Target")[feature]
        .agg(["mean", "std", "min", "max"])
        .round(5)
    )

print("\nFTIR INVESTIGATION COMPLETED!")
