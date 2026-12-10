"""
Independent Butter adulteration image detector.

Uses Butter-specific preprocessing and 92-dim colour/gloss/texture features
(ml.butter_features) and loads its own saved model artifact:
    ml/models/butter_adulteration_model.joblib

Completely isolated from the five existing protected detectors (milk, turmeric,
black pepper, red chilli, cinnamon). Never fabricates predictions if no trained
Butter model artifact exists.
"""
from pathlib import Path

import joblib
import numpy as np

from ml.butter_features import FEATURE_VERSION, extract_features

MODEL_PATH = Path(__file__).resolve().parent / "models" / "butter_adulteration_model.joblib"

EXPLAINABLE_INDICES = [
    (7, "LAB yellowness (b* mean)"),
    (8, "LAB yellowness spread (b* std)"),
    (12, "HSV saturation mean"),
    (15, "HSV brightness mean"),
    (66, "Specular highlight ratio"),
    (73, "Surface sharpness / grain (Laplacian variance)"),
    (84, "Texture contrast (GLCM 0 deg)"),
    (85, "Texture homogeneity (GLCM 0 deg)"),
]


class ButterDetector:
    """Lazy-loading predictor for genuine trained Butter adulteration models."""

    def __init__(self, model_path=MODEL_PATH):
        self.model_path = Path(model_path)
        self.bundle = None

    def is_trained(self):
        return self.model_path.exists()

    def get_status(self):
        if not self.is_trained():
            return {
                "trained": False,
                "model_path": str(self.model_path),
                "feature_version": FEATURE_VERSION,
                "message": (
                    "Butter detection model is not trained yet because genuine "
                    "labelled Butter training images have not been provided."
                ),
            }
        bundle = self._load()
        return {
            "trained": True,
            "model_path": str(self.model_path),
            "model_name": bundle.get("model_name"),
            "feature_version": bundle.get("feature_version"),
            "classes": bundle.get("classes", []),
            "trained_at": bundle.get("trained_at"),
        }

    def _load(self):
        if self.bundle is None:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    "Butter detection model has not been trained yet. "
                    "Place genuine labelled butter images in dataset/butter/ and run "
                    "python -m ml.train_butter_model to train "
                    "ml/models/butter_adulteration_model.joblib."
                )
            bundle = joblib.load(self.model_path)
            saved_version = bundle.get("feature_version")
            if saved_version != FEATURE_VERSION:
                raise ValueError(
                    f"Incompatible butter feature version: expected {FEATURE_VERSION}, "
                    f"found {saved_version}."
                )
            self.bundle = bundle
        return self.bundle

    def _explain_features(self, features_vec, bundle):
        """Summarize notable visual deviations vs pure-butter reference features."""
        ref = bundle.get("pure_reference_stats")
        if not ref:
            return []
        mean = np.asarray(ref["mean"], dtype=np.float64)
        std = np.asarray(ref["std"], dtype=np.float64)
        cues = []
        for idx, label in EXPLAINABLE_INDICES:
            if idx >= len(features_vec):
                continue
            z = float((features_vec[idx] - mean[idx]) / std[idx])
            if abs(z) >= 1.5:
                direction = "higher" if z > 0 else "lower"
                cues.append(f"{label} is {abs(z):.1f} SD {direction} than pure butter baseline")
        return cues[:4]

    def predict(self, image_path):
        """Run independent butter preprocessing, feature extraction, and prediction."""
        image_file = Path(image_path)
        if not image_file.exists():
            return {
                "success": False,
                "error": "Uploaded butter image was not found.",
            }

        try:
            bundle = self._load()
        except FileNotFoundError as err:
            return {
                "success": False,
                "model_trained": False,
                "error": str(err),
            }
        except Exception as err:
            return {
                "success": False,
                "error": f"Failed to load butter model: {err}",
            }

        try:
            features_vec = extract_features(image_file)
            features = features_vec.reshape(1, -1)
            model = bundle["model"]
            predicted_label = str(model.predict(features)[0])

            confidence = None
            probabilities = {}
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(features)[0]
                classes = [str(c) for c in getattr(model, "classes_", bundle.get("classes", []))]
                confidence = float(np.max(probs))
                probabilities = {cls: float(p) for cls, p in zip(classes, probs)}

            normalized_label = predicted_label.strip().lower()
            is_pure = normalized_label in ("pure", "unadulterated", "genuine")
            is_adulterated = not is_pure

            adulterant_detected = None
            if is_adulterated:
                adulterant_detected = (
                    "vanaspati" if normalized_label == "adulterated" else normalized_label
                )

            cues = self._explain_features(features_vec, bundle)
            explanation_note = (
                "Visual feature cues (" + "; ".join(cues) + "). "
                if cues else ""
            ) + "Preliminary visual screening indicator only; does not prove chemical adulteration."

            return {
                "success": True,
                "model_trained": True,
                "food": "Butter",
                "predicted_class": predicted_label,
                "prediction": "adulterated" if is_adulterated else "pure",
                "is_adulterated": is_adulterated,
                "adulterant_detected": adulterant_detected,
                "confidence": confidence,
                "probabilities": probabilities,
                "model_used": bundle.get("model_name", "Butter Colour & Texture Classifier"),
                "feature_version": FEATURE_VERSION,
                "feature_cues": cues,
                "message": explanation_note,
            }
        except Exception as err:
            return {
                "success": False,
                "error": f"Butter prediction failed: {err}",
            }


butter_detector = ButterDetector()
