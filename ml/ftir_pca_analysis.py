
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

print("Loading FTIR dataset...")

path = (
    "dataset/Multimodal Dataset for Turmeric Adulteration Detec/"
    "FTIR Spectroscopy/FTIR_Data.csv"
)

df = pd.read_csv(path)

sample_col = next(
    c for c in df.columns
    if "sample" in c.lower() and "id" in c.lower()
)

df = df[df[sample_col].astype(str) != "T0S10"].copy()

y = pd.to_numeric(
    df["Target"].astype(str).str.replace("%", "", regex=False)
).astype(int)

X = df.drop(columns=[sample_col, "Target"])
X = X.loc[:, ~X.columns.astype(str).str.startswith("Unnamed")]
X = X.apply(pd.to_numeric, errors="coerce")

valid = X.notna().all(axis=1) & y.notna()
X = X.loc[valid]
y = y.loc[valid]

print("Samples:", len(X))
print("Features:", X.shape[1])

print("\nScaling features...")
X_scaled = StandardScaler().fit_transform(X)

print("Running PCA...")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print(
    "Explained variance:",
    round(sum(pca.explained_variance_ratio_) * 100, 2),
    "%"
)

# Save PCA coordinates
pca_df = pd.DataFrame({
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1],
    "Target": y.to_numpy()
})

pca_df.to_csv(
    "dataset/processed/ftir_pca_coordinates.csv",
    index=False
)

# Plot
plt.figure(figsize=(11, 8))

for label in sorted(y.unique()):
    mask = y.to_numpy() == label

    plt.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        label=f"{label}% adulteration",
        alpha=0.75
    )

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA Visualization of FTIR Spectral Data")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

output = "dataset/processed/ftir_pca_analysis.png"
plt.savefig(output, dpi=300)
plt.close()

print("\nGraph saved:", output)
print("Coordinates saved: dataset/processed/ftir_pca_coordinates.csv")
print("\nPCA ANALYSIS COMPLETED!")
