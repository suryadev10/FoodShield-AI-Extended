

import pandas as pd
from pathlib import Path

# ==========================================
# 1. DEFINE PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_DIR
    / "dataset"
    / "Multimodal Dataset for Turmeric Adulteration Detec"
)

IMAGE_FILE = (
    DATASET_DIR
    / "Image"
    / "EfficientNetB0_Image_Features"
    / "EfficientNetB0_Image_Features.csv"
)

FTIR_FILE = DATASET_DIR / "FTIR Spectroscopy" / "FTIR_Data.csv"

COLOR_FILE = (
    DATASET_DIR
    / "Color Measurement"
    / "Hunter_Lab_colorimeter.csv"
)

OUTPUT_DIR = PROJECT_DIR / "dataset" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "turmeric_multimodal.csv"


# ==========================================
# 2. LOAD DATASETS
# ==========================================

print("\nLoading datasets...")

image_df = pd.read_csv(IMAGE_FILE)
ftir_df = pd.read_csv(FTIR_FILE)
color_df = pd.read_csv(COLOR_FILE)

print("Image dataset:", image_df.shape)
print("FTIR dataset:", ftir_df.shape)
print("Colour dataset:", color_df.shape)


# ==========================================
# 3. CLEAN COLUMN NAMES
# ==========================================

# Standardize FTIR sample ID column
ftir_df = ftir_df.rename(
    columns={"Sample ID": "Sample_ID"}
)

# Remove completely empty columns
image_df = image_df.dropna(axis=1, how="all")
ftir_df = ftir_df.dropna(axis=1, how="all")
color_df = color_df.dropna(axis=1, how="all")

# Remove accidental unnamed columns only if completely empty
for df_name, df in [
    ("Image", image_df),
    ("FTIR", ftir_df),
    ("Colour", color_df)
]:
    unnamed_columns = [
        col for col in df.columns
        if str(col).startswith("Unnamed:")
    ]

    for col in unnamed_columns:
        if df[col].isna().all():
            df.drop(columns=[col], inplace=True)


# ==========================================
# 4. STANDARDIZE TARGET LABELS
# ==========================================

image_df["Target"] = pd.to_numeric(
    image_df["Target"],
    errors="raise"
).astype(int)

for df in [ftir_df, color_df]:
    df["Target"] = (
        df["Target"]
        .astype(str)
        .str.replace("%", "", regex=False)
    )

    df["Target"] = pd.to_numeric(
        df["Target"],
        errors="raise"
    ).astype(int)


# ==========================================
# 5. VALIDATE SAMPLE IDs
# ==========================================

print("\nChecking sample alignment...")

assert image_df["Sample_ID"].is_unique, (
    "Duplicate Sample_ID found in image dataset"
)

assert ftir_df["Sample_ID"].is_unique, (
    "Duplicate Sample_ID found in FTIR dataset"
)

assert color_df["Sample_ID"].is_unique, (
    "Duplicate Sample_ID found in colour dataset"
)

assert set(image_df["Sample_ID"]) == set(ftir_df["Sample_ID"]), (
    "Image and FTIR sample IDs do not match"
)

assert set(image_df["Sample_ID"]) == set(color_df["Sample_ID"]), (
    "Image and colour sample IDs do not match"
)


# ==========================================
# 6. VALIDATE TARGET LABELS
# ==========================================

image_targets = (
    image_df.set_index("Sample_ID")["Target"].sort_index()
)

ftir_targets = (
    ftir_df.set_index("Sample_ID")["Target"].sort_index()
)

color_targets = (
    color_df.set_index("Sample_ID")["Target"].sort_index()
)

assert image_targets.equals(ftir_targets), (
    "Image and FTIR target labels do not match"
)

assert image_targets.equals(color_targets), (
    "Image and colour target labels do not match"
)

print("All sample IDs match.")
print("All target labels match.")


# ==========================================
# 7. MERGE THREE DATASETS
# ==========================================

print("\nCombining modalities...")

merged = image_df.merge(
    ftir_df,
    on=["Sample_ID", "Target"],
    how="inner",
    validate="one_to_one"
)

merged = merged.merge(
    color_df,
    on=["Sample_ID", "Target"],
    how="inner",
    suffixes=("", "_color"),
    validate="one_to_one"
)

assert len(merged) == len(image_df), (
    "Unexpected sample loss during merging"
)


# ==========================================
# 8. REMOVE KNOWN EXACT DUPLICATE IMAGE
# ==========================================

# T0S09 and T0S10 were identified as byte-identical images.
# Keep T0S09 and exclude T0S10 to avoid duplicate leakage.

merged = merged.loc[
    merged["Sample_ID"] != "T0S10"
].copy()

merged = (
    merged
    .sort_values("Sample_ID")
    .reset_index(drop=True)
)


# ==========================================
# 9. FINAL DATA VALIDATION
# ==========================================

print("\nPerforming final validation...")

missing_values = int(merged.isnull().sum().sum())

duplicate_ids = int(merged["Sample_ID"].duplicated().sum())

assert missing_values == 0, (
    f"Dataset contains {missing_values} missing values"
)

assert duplicate_ids == 0, (
    f"Dataset contains {duplicate_ids} duplicate sample IDs"
)

assert "Sample_ID" in merged.columns
assert "Target" in merged.columns

assert len(merged) == 349, (
    f"Expected 349 samples, found {len(merged)}"
)


# ==========================================
# 10. SAVE FINAL DATASET
# ==========================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

merged.to_csv(
    OUTPUT_FILE,
    index=False
)


# ==========================================
# 11. DISPLAY FINAL RESULTS
# ==========================================

print("\n" + "=" * 45)
print("MULTIMODAL DATASET CREATED SUCCESSFULLY")
print("=" * 45)

print("\nTotal samples:", len(merged))
print("Total columns:", len(merged.columns))
print("Total missing values:", missing_values)
print("Duplicate sample IDs:", duplicate_ids)

print("\nAdulteration level distribution:")

print(
    merged["Target"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nDataset dimensions:", merged.shape)

print("\nSaved file:")
print(OUTPUT_FILE)

print("\nAll validation checks passed!")
