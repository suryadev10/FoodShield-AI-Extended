from pathlib import Path
import numpy as np
import tensorflow as tf

MODEL_PATH = Path(__file__).parent / "models" / "turmeric_identity_best.keras"

class TurmericIdentityDetector:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Identity model not found: {MODEL_PATH}")

        self.model = tf.keras.models.load_model(MODEL_PATH)

    def predict(self, image_path):
        try:
            image = tf.keras.utils.load_img(
                image_path,
                target_size=(224, 224),
                color_mode="rgb"
            )

            image_array = tf.keras.utils.img_to_array(image)
            image_array = np.expand_dims(image_array, axis=0)

            score = float(self.model.predict(image_array, verbose=0)[0][0])

            return {
                "success": True,
                "is_turmeric": score >= 0.5,
                "score": round(score, 4),
                "status": "TURMERIC" if score >= 0.5 else "NOT_TURMERIC"
            }

        except Exception as error:
            return {
                "success": False,
                "error": str(error)
            }


turmeric_identity_detector = TurmericIdentityDetector()
