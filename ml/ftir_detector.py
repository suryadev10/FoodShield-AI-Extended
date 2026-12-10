
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# Locate the saved FTIR model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "turmeric_ftir_svm.joblib"


class FTIRDetector:

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"FTIR model not found: {MODEL_PATH}"
            )

        saved_data = joblib.load(MODEL_PATH)

        self.model = saved_data["model"]
        self.feature_names = saved_data["feature_names"]
        self.classes = saved_data["classes"]

        if len(self.feature_names) != 2522:
            raise ValueError(
                "The saved model does not contain 2522 FTIR features."
            )

    def predict_csv(self, csv_path):

        # Read the uploaded spectral CSV
        data = pd.read_csv(csv_path)

        # Require exactly the trained spectral feature columns
        if list(data.columns) != self.feature_names:
            raise ValueError(
                "CSV columns do not match the FTIR training features. "
                "Expected all 2522 spectral columns in the original order."
            )

        if data.empty:
            raise ValueError("The CSV file contains no samples.")

        # Convert all values to numeric
        data = data.apply(pd.to_numeric, errors="raise")

        # Reject missing or infinite values
        values = data.to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                "The CSV contains missing or invalid spectral values."
            )

        # Predict adulteration percentage
        predictions = self.model.predict(data)

        results = []

        for prediction in predictions:
            percentage = int(prediction)

            results.append({
                "predicted_level": percentage,
                "prediction_label": (
                    "Pure turmeric"
                    if percentage == 0
                    else f"{percentage}% wheat-flour adulteration"
                )
            })

        return results


# Create one reusable detector instance
ftir_detector = FTIRDetector()
