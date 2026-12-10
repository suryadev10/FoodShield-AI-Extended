"""
Experimental Butter adulterant-material recognition detector.

CRITICAL SCIENTIFIC BOUNDARIES:
  - Does NOT authenticate butter (never outputs pure butter or adulterated butter).
  - Never feeds predictions into FoodShield health-risk fusion (bypass_health_fusion=True).
  - Applies an Out-of-Distribution (One-Class SVM) + confidence/margin rejection gate;
    any rejected or ambiguous sample returns status="inconclusive".
  - Separate artifact path: ml/models/experimental_butter_adulterant_model.joblib.
"""
from pathlib import Path

import joblib
import numpy as np

from ml.butter_features import FEATURE_VERSION, extract_features
from ml.experimental_butter_pipeline import EXPERIMENTAL_STATUS_TEXT

EXPERIMENTAL_MODEL_PATH = (
    Path(__file__).resolve().parent / "models" / "experimental_butter_adulterant_model.joblib"
)


class ExperimentalButterDetector:
    """Lazy-loading experimental adulterant recognizer with OOD `inconclusive` rejection."""

    def __init__(self, model_path=EXPERIMENTAL_MODEL_PATH):
        self.model_path = Path(model_path)
        self.bundle = None

    def is_trained(self):
        return self.model_path.exists()

    def get_status(self):
        if not self.is_trained():
            return {
                "trained": False,
                "experimental": True,
                "authenticates_butter": False,
                "notice": EXPERIMENTAL_STATUS_TEXT,
                "model_path": str(self.model_path),
                "feature_version": FEATURE_VERSION,
                "message": (
                    "Experimental adulterant recognizer is not trained yet. "
                    "Supply >=2 verified adulterant classes (>=20 non-duplicate images "
                    "across >=5 batches per class) in dataset/butter/experimental_adulterants/."
                ),
            }
        bundle = self._load()
        return {
            "trained": True,
            "experimental": True,
            "authenticates_butter": False,
            "notice": EXPERIMENTAL_STATUS_TEXT,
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
                    "Experimental Butter adulterant model has not been trained yet."
                )
            bundle = joblib.load(self.model_path)
            if bundle.get("feature_version") != FEATURE_VERSION:
                raise ValueError(
                    f"Feature version mismatch: expected {FEATURE_VERSION}, "
                    f"found {bundle.get('feature_version')}."
                )
            if not bundle.get("experimental"):
                raise ValueError("Loaded artifact is not marked as an experimental model.")
            self.bundle = bundle
        return self.bundle

    def predict(self, image_path):
        """Recognize similarity to known adulterant materials or reject as `inconclusive`."""
        image_file = Path(image_path)
        if not image_file.exists():
            return {
                "success": False,
                "experimental": True,
                "authenticates_butter": False,
                "bypass_health_fusion": True,
                "notice": EXPERIMENTAL_STATUS_TEXT,
                "error": "Uploaded image was not found.",
            }

        try:
            bundle = self._load()
        except FileNotFoundError as err:
            return {
                "success": False,
                "model_trained": False,
                "experimental": True,
                "authenticates_butter": False,
                "bypass_health_fusion": True,
                "notice": EXPERIMENTAL_STATUS_TEXT,
                "error": str(err),
            }
        except Exception as err:
            return {
                "success": False,
                "experimental": True,
                "authenticates_butter": False,
                "bypass_health_fusion": True,
                "notice": EXPERIMENTAL_STATUS_TEXT,
                "error": f"Failed to load experimental model: {err}",
            }

        try:
            features = extract_features(image_file).reshape(1, -1)
            model = bundle["model"]
            ood_gate = bundle.get("ood_gate")

            conf_threshold = float(bundle.get("confidence_threshold", 0.65))
            min_margin = float(bundle.get("min_margin", 0.12))

            probs = model.predict_proba(features)[0]
            classes = [str(c) for c in getattr(model, "classes_", bundle.get("classes", []))]
            prob_map = {cls: float(p) for cls, p in zip(classes, probs)}

            order = np.argsort(probs)[::-1]
            top_idx = int(order[0])
            top_label = classes[top_idx]
            top_conf = float(probs[top_idx])
            second_conf = float(probs[int(order[1])]) if len(order) > 1 else 0.0
            margin = top_conf - second_conf

            ood_decision = int(ood_gate.predict(features)[0]) if ood_gate is not None else 1
            ood_score = (
                float(ood_gate.decision_function(features)[0])
                if ood_gate is not None and hasattr(ood_gate, "decision_function")
                else None
            )

            rejection_reasons = []
            if ood_decision == -1:
                rejection_reasons.append("outside experimental adulterant distribution (OOD)")
            if top_conf < conf_threshold:
                rejection_reasons.append(
                    f"calibrated confidence {top_conf:.2f} < {conf_threshold:.2f}"
                )
            if margin < min_margin:
                rejection_reasons.append(f"class margin {margin:.2f} < {min_margin:.2f}")

            if rejection_reasons:
                return {
                    "success": True,
                    "model_trained": True,
                    "experimental": True,
                    "authenticates_butter": False,
                    "bypass_health_fusion": True,
                    "notice": EXPERIMENTAL_STATUS_TEXT,
                    "food": "Butter",
                    "status": "inconclusive",
                    "prediction": "inconclusive",
                    "matched_adulterant_material": None,
                    "adulterant_detected": None,
                    "is_adulterated": None,
                    "is_pure_butter": None,
                    "confidence": None,
                    "ood_inlier": ood_decision == 1,
                    "ood_score": ood_score,
                    "probabilities": prob_map,
                    "rejection_reasons": rejection_reasons,
                    "model_used": bundle.get("model_name", "Experimental Butter Adulterant Recognizer"),
                    "feature_version": FEATURE_VERSION,
                    "message": (
                        "Inconclusive: sample could not be reliably matched to a known "
                        "reference adulterant material (" + "; ".join(rejection_reasons) + "). "
                        + EXPERIMENTAL_STATUS_TEXT
                    ),
                }

            return {
                "success": True,
                "model_trained": True,
                "experimental": True,
                "authenticates_butter": False,
                "bypass_health_fusion": True,
                "notice": EXPERIMENTAL_STATUS_TEXT,
                "food": "Butter",
                "status": "experimental_material_match",
                "prediction": "experimental_material_match",
                "matched_adulterant_material": top_label,
                "adulterant_detected": None,
                "is_adulterated": None,
                "is_pure_butter": None,
                "confidence": top_conf,
                "ood_inlier": True,
                "ood_score": ood_score,
                "probabilities": prob_map,
                "rejection_reasons": [],
                "model_used": bundle.get("model_name", "Experimental Butter Adulterant Recognizer"),
                "feature_version": FEATURE_VERSION,
                "message": (
                    f"Experimental similarity match to reference material '{top_label}'. "
                    "Does not confirm butter adulteration or butter purity. "
                    + EXPERIMENTAL_STATUS_TEXT
                ),
            }
        except Exception as err:
            return {
                "success": False,
                "experimental": True,
                "authenticates_butter": False,
                "bypass_health_fusion": True,
                "notice": EXPERIMENTAL_STATUS_TEXT,
                "error": f"Experimental adulterant prediction failed: {err}",
            }


experimental_butter_detector = ExperimentalButterDetector()
