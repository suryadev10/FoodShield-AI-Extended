"""
Image detector for Red Chilli Powder and Cinnamon Powder.

Same approach as the turmeric V2 model (image_detector_v2.py):
EfficientNetB0 (ImageNet weights, average pooling) turns the photo into
1280 numbers, then a trained StandardScaler + RBF-SVM classifies them.

The SVMs were trained in Google Colab (train_chilli_cinnamon_colab.ipynb).
Each .joblib file holds the model plus a label table, e.g.
    "wood_sawdust_10" -> {"adulterant": "wood_sawdust", "percentage": 10}
Unlike turmeric V2, the SVM was trained with probability=True, so it returns
a confidence value and the normal image + chemical fusion and health-impact
lookup in fusion.py work for these foods.
"""
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parent / "models"


class NewFoodDetector:
    _feature_extractor = None  # EfficientNetB0, loaded once and shared

    def __init__(self, food, display_name):
        self.food = food
        self.display_name = display_name
        self.model_path = MODEL_DIR / f"{food}_adulteration_svm.joblib"
        self.bundle = None  # loaded on first use so the app starts even without it

    @classmethod
    def _extractor(cls):
        if cls._feature_extractor is None:
            import tensorflow as tf
            cls._feature_extractor = tf.keras.applications.EfficientNetB0(
                weights="imagenet", include_top=False, pooling="avg"
            )
        return cls._feature_extractor

    def predict(self, image_path):
        try:
            if self.bundle is None:
                if not self.model_path.exists():
                    return {"success": False,
                            "error": f"Model file missing: ml/models/{self.model_path.name}"}
                self.bundle = joblib.load(self.model_path)

            model = self.bundle["model"]
            label_info = self.bundle["label_info"]

            image = Image.open(image_path).convert("RGB").resize((224, 224))
            array = np.expand_dims(np.asarray(image, dtype=np.float32), axis=0)
            features = self._extractor().predict(array, verbose=0)

            label = str(model.predict(features)[0])
            confidence = float(np.max(model.predict_proba(features)[0]))
            info = label_info.get(label, {"adulterant": None, "percentage": 0})
            adulterated = info["percentage"] > 0

            return {
                "success": True,
                "food": self.display_name,
                "predicted_class": label,
                "prediction": "adulterated" if adulterated else "pure",
                "is_adulterated": adulterated,
                "adulterant_detected": info["adulterant"],
                "adulteration_percentage": info["percentage"],
                "confidence": confidence,
                "model_used": "EfficientNetB0 + SVM",
            }
        except Exception as error:
            return {"success": False, "error": f"Prediction failed: {error}"}


chilli_detector = NewFoodDetector("red_chilli", "Red Chilli Powder")
cinnamon_detector = NewFoodDetector("cinnamon", "Cinnamon Powder")
