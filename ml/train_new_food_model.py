"""
Train the final Red Chilli / Cinnamon SVM from the features extracted in Colab.
Same pipeline as train_image_model_v2.py (turmeric), with probability=True.
Takes seconds - no TensorFlow needed for this step.

Put the CSVs from Colab here first:
    dataset/features/red_chilli_features.csv
    dataset/features/cinnamon_features.csv
Then, from the project root:
    python ml/train_new_food_model.py red_chilli
    python ml/train_new_food_model.py cinnamon
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FOOD = sys.argv[1] if len(sys.argv) > 1 else "red_chilli"
DATASET_FILE = Path("dataset/features") / f"{FOOD}_features.csv"
MODEL_FILE = Path("ml/models") / f"{FOOD}_adulteration_svm.joblib"

df = pd.read_csv(DATASET_FILE)
X = df[[c for c in df.columns if c.startswith("Feature_")]]
y = df["Label"].astype(str)
print("Dataset shape:", X.shape)
print(y.value_counts().sort_index())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SVC(kernel="rbf", C=1, gamma="scale", class_weight="balanced",
                       probability=True, random_state=42)),
])
print("\nTraining SVM model...")
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("\n========== MODEL RESULTS ==========")
print(f"Accuracy (all classes): {accuracy_score(y_test, pred) * 100:.2f}%")
to_bin = lambda s: (pd.Series(s).values != "pure").astype(int)
print(f"Accuracy (pure vs adulterated): {accuracy_score(to_bin(y_test), to_bin(pred)) * 100:.2f}%")
print(classification_report(y_test, pred, zero_division=0))
print(confusion_matrix(y_test, pred, labels=sorted(y.unique())))

first = df.drop_duplicates("Label").set_index("Label")
label_info = {
    lab: {"adulterant": first.loc[lab, "Adulterant"] if isinstance(first.loc[lab, "Adulterant"], str)
          and first.loc[lab, "Adulterant"] else None,
          "percentage": float(first.loc[lab, "Percentage"])}
    for lab in first.index
}

MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
joblib.dump({"model": model, "label_info": label_info, "food": FOOD}, MODEL_FILE)
print("\nModel saved to:", MODEL_FILE)
