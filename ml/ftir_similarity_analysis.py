
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import pairwise_distances

print("Loading FTIR dataset...")

file_path = (
    "dataset/Multimodal Dataset for Turmeric Adulteration Detec/"
    "FTIR Spectroscopy/FTIR_Data.csv"
)

df = pd.read_csv(file_path)

sample_col = next(
    c for c in df.columns
    if "sample" in c.lower() and "id" in c.lower()
)
target_col = next(
    c for c in df.columns
    if c.lower() == "target"
)

df = df[df[sample_col].astype(str) != "T0S10"].copy()

y = pd.to_numeric(
    df[target_col].astype(str).str.replace("%", "", regex=False),
    errors="coerce"
)

X = df.drop(columns=[sample_col, target_col])
X = X.loc[:, ~X.columns.astype(str).str.startswith("Unnamed")]
X = X.apply(pd.to_numeric, errors="coerce")

valid = y.notna() & X.notna().all(axis=1)
X = X.loc[valid].reset_index(drop=True)
y = y.loc[valid].astype(int).reset_index(drop=True)

print("Samples:", len(X))
print("Features:", X.shape[1])

# Standardize features for descriptive similarity analysis
X_scaled = StandardScaler().fit_transform(X)

# Calculate pairwise cosine similarity
similarity = cosine_similarity(X_scaled)

# Calculate pairwise Euclidean distances
distances = pairwise_distances(X_scaled, metric="euclidean")

same_class = []
different_class = []

for i in range(len(y)):
    for j in range(i + 1, len(y)):
        if y.iloc[i] == y.iloc[j]:
            same_class.append(similarity[i, j])
        else:
            different_class.append(similarity[i, j])

print("\nPAIRWISE COSINE SIMILARITY")
print("Same class average:",
      round(float(np.mean(same_class)), 4))
print("Different class average:",
      round(float(np.mean(different_class)), 4))

print("\nPAIRWISE DISTANCE")
same_dist = []
different_dist = []

for i in range(len(y)):
    for j in range(i + 1, len(y)):
        if y.iloc[i] == y.iloc[j]:
            same_dist.append(distances[i, j])
        else:
            different_dist.append(distances[i, j])

print("Same class average distance:",
      round(float(np.mean(same_dist)), 4))
print("Different class average distance:",
      round(float(np.mean(different_dist)), 4))

# Nearest-neighbour analysis
np.fill_diagonal(distances, np.inf)

nearest_indices = np.argmin(distances, axis=1)

nearest_labels = y.iloc[nearest_indices].to_numpy()
true_labels = y.to_numpy()

nearest_accuracy = np.mean(nearest_labels == true_labels)

print("\nNEAREST NEIGHBOUR ANALYSIS")
print("Same-class nearest neighbours:",
      f"{nearest_accuracy * 100:.2f}%")

# Per-class nearest-neighbour results
print("\nPER-CLASS NEAREST NEIGHBOUR RESULTS")

for label in sorted(y.unique()):
    mask = true_labels == label
    score = np.mean(nearest_labels[mask] == true_labels[mask])
    print(f"Class {label}%: {score * 100:.2f}%")

# Average similarity between each pair of classes
print("\nCLASS-TO-CLASS SIMILARITY")

class_labels = sorted(y.unique())
class_similarity = pd.DataFrame(
    index=class_labels,
    columns=class_labels,
    dtype=float
)

for a in class_labels:
    for b in class_labels:
        mask_a = y.to_numpy() == a
        mask_b = y.to_numpy() == b

        values = similarity[np.ix_(mask_a, mask_b)]

        if a == b:
            values = values.copy()
            np.fill_diagonal(values, np.nan)

        class_similarity.loc[a, b] = np.nanmean(values)

print(class_similarity.round(3).to_string())

# Save results
class_similarity.to_csv(
    "dataset/processed/ftir_class_similarity.csv"
)

summary = pd.DataFrame({
    "Measure": [
        "Same-class average cosine similarity",
        "Different-class average cosine similarity",
        "Same-class average Euclidean distance",
        "Different-class average Euclidean distance",
        "Nearest-neighbour same-class percentage"
    ],
    "Value": [
        np.mean(same_class),
        np.mean(different_class),
        np.mean(same_dist),
        np.mean(different_dist),
        nearest_accuracy * 100
    ]
})

summary.to_csv(
    "dataset/processed/ftir_similarity_summary.csv",
    index=False
)

print("\nSaved:")
print("dataset/processed/ftir_class_similarity.csv")
print("dataset/processed/ftir_similarity_summary.csv")

print("\nSIMILARITY ANALYSIS COMPLETED!")
