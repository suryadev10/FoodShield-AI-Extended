
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances

path = (
    "dataset/Multimodal Dataset for Turmeric Adulteration Detec/"
    "FTIR Spectroscopy/FTIR_Data.csv"
)

df = pd.read_csv(path)

sample_col = next(
    c for c in df.columns
    if "sample" in c.lower() and "id" in c.lower()
)
target_col = "Target"

df = df[df[sample_col].astype(str) != "T0S10"].copy()

y = pd.to_numeric(
    df[target_col].astype(str).str.replace("%", "", regex=False)
).astype(int)

X = df.drop(columns=[sample_col, target_col])
X = X.loc[:, ~X.columns.astype(str).str.startswith("Unnamed")]
X = X.apply(pd.to_numeric, errors="coerce")

valid = X.notna().all(axis=1) & y.notna()
X = X.loc[valid].reset_index(drop=True)
y = y.loc[valid].reset_index(drop=True)
ids = df.loc[valid, sample_col].reset_index(drop=True)

X_scaled = StandardScaler().fit_transform(X)

distances = pairwise_distances(X_scaled)
np.fill_diagonal(distances, np.inf)

nearest = np.argmin(distances, axis=1)

results = []

for i in range(len(y)):
    j = nearest[i]

    results.append({
        "Sample_ID": ids.iloc[i],
        "Actual_Class": y.iloc[i],
        "Nearest_Sample": ids.iloc[j],
        "Nearest_Class": y.iloc[j],
        "Distance": distances[i, j],
        "Correct_Neighbour": y.iloc[i] == y.iloc[j]
    })

result_df = pd.DataFrame(results)

print("\n5% CLASS NEAREST NEIGHBOURS")
print(
    result_df[result_df["Actual_Class"] == 5]
    .to_string(index=False)
)

print("\n9% CLASS NEAREST NEIGHBOURS")
print(
    result_df[result_df["Actual_Class"] == 9]
    .to_string(index=False)
)

result_df.to_csv(
    "dataset/processed/ftir_nearest_neighbour_details.csv",
    index=False
)

print("\nSaved: dataset/processed/ftir_nearest_neighbour_details.csv")
