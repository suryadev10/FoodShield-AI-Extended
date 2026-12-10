

import sys
from pathlib import Path

# Add the project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from ml.ftir_detector import ftir_detector

source = (
    PROJECT_ROOT
    / "dataset"
    / "Multimodal Dataset for Turmeric Adulteration Detec"
    / "FTIR Spectroscopy"
    / "FTIR_Data.csv"
)

data = pd.read_csv(source)

features = data.drop(
    columns=["Sample ID", "Target", "Unnamed: 2524"],
    errors="ignore"
)

test_sample = features.iloc[[0]]

test_sample.to_csv(
    PROJECT_ROOT / "ftir_test_sample.csv",
    index=False
)

print("Test CSV created successfully.")
print("Number of spectral columns:", len(test_sample.columns))
print("Known dataset target:", data.iloc[0]["Target"])
