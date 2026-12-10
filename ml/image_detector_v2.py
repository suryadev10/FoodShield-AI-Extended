
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
from PIL import Image


class TurmericImageDetectorV2:

    def __init__(self):
        self.model_path = Path(
            "ml/models/turmeric_adulteration_svm_v2.joblib"
        )

        print("Loading EfficientNetB0...")

        self.feature_extractor = (
            tf.keras.applications.EfficientNetB0(
                weights="imagenet",
                include_top=False,
                pooling="avg"
            )
        )

        print("Loading trained SVM model...")

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found: {self.model_path}"
            )

        self.classifier = joblib.load(self.model_path)

        print("Turmeric Image Detector V2 loaded successfully!")

    def extract_features(self, image_path):

        try:
            image = Image.open(image_path).convert("RGB")
            image = image.resize((224, 224))

            image_array = np.asarray(
                image,
                dtype=np.float32
            )

            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            features = self.feature_extractor.predict(
                image_array,
                verbose=0
            )

            if features.shape != (1, 1280):
                raise ValueError(
                    f"Unexpected feature shape: {features.shape}"
                )

            if not np.isfinite(features).all():
                raise ValueError("Invalid feature values")

            return features

        except Exception as error:
            print(f"Image feature extraction error: {error}")
            return None

    def predict(self, image_path):

        features = self.extract_features(image_path)

        if features is None:
            return {
                "success": False,
                "error": "Could not process the uploaded image"
            }

        try:
            predicted_percentage = int(
                self.classifier.predict(features)[0]
            )

            # SVC was trained without probability=True.
            # Do not present a fabricated confidence score.

            return {
                "success": True,
                "food": "Turmeric",
                "prediction": predicted_percentage,
                "adulteration_percentage": predicted_percentage,
                "status": (
                    "Pure"
                    if predicted_percentage == 0
                    else "Adulterated"
                ),
                "adulterant": (
                    None
                    if predicted_percentage == 0
                    else "Wheat flour"
                ),
                "model": "EfficientNetB0 + SVM V2",
                "message": (
                    "Estimated wheat-flour adulteration level "
                    "in turmeric powder."
                )
            }

        except Exception as error:
            return {
                "success": False,
                "error": f"Prediction failed: {error}"
            }


# Create detector instance
turmeric_detector_v2 = TurmericImageDetectorV2()
