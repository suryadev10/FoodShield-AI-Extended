
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

STABILITY_FILE = (
    PROJECT_DIR / "dataset" / "processed"
    / "ftir_feature_stability.csv"
)

OUTPUT_DIR = PROJECT_DIR / "dataset" / "processed"

print("\nLoading feature stability results...")

df = pd.read_csv(STABILITY_FILE)

# Select features appearing in all 25 folds
stable = df[df["Times_Selected"] == 25].copy()

stable["Wavenumber"] = pd.to_numeric(
    stable["FTIR_Feature"], errors="coerce"
)

stable = stable.dropna(subset=["Wavenumber"])

print("\nStable features:", len(stable))
print("\nStable FTIR wavenumbers:")
print(stable["Wavenumber"].sort_values().to_string(index=False))

# Group stable features into numerical regions
bins = [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500]
labels = [
    "0-500", "500-1000", "1000-1500", "1500-2000",
    "2000-2500", "2500-3000", "3000-3500",
    "3500-4000", "4000-4500"
]

stable["Spectral_Region"] = pd.cut(
    stable["Wavenumber"],
    bins=bins,
    labels=labels,
    right=False
)

distribution = (
    stable["Spectral_Region"]
    .value_counts(sort=False)
    .rename_axis("Spectral Region")
    .reset_index(name="Stable Feature Count")
)

print("\nFEATURE DISTRIBUTION BY REGION")
print(distribution.to_string(index=False))

# Save distribution
distribution.to_csv(
    OUTPUT_DIR / "ftir_spectral_distribution.csv",
    index=False
)

# Plot
plt.figure(figsize=(11, 5))

plt.bar(
    distribution["Spectral Region"].astype(str),
    distribution["Stable Feature Count"]
)

plt.xlabel("Wavenumber Region (cm-1)")
plt.ylabel("Number of Stable Features")
plt.title("Distribution of 35 Stable FTIR Features")
plt.xticks(rotation=35)
plt.tight_layout()

plot_file = OUTPUT_DIR / "ftir_spectral_distribution.png"
plt.savefig(plot_file, dpi=300)
plt.close()

print("\nGraph saved:", plot_file)
print("\nCSV saved: dataset/processed/ftir_spectral_distribution.csv")
print("\nSPECTRAL DISTRIBUTION ANALYSIS COMPLETED!")
