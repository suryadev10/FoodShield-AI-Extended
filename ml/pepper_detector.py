import os
from collections import defaultdict

from inference_sdk import (
    InferenceHTTPClient,
    InferenceConfiguration
)


class BlackPepperDetector:

    MODEL_ID = "pepper-adulteration-detection/1"
    CONFIDENCE_THRESHOLD = 0.25

    def __init__(self):
        self.api_key = os.environ.get("ROBOFLOW_API_KEY")

    def predict(self, image_path):

        if not self.api_key:
            return {
                "success": False,
                "error": "Roboflow API key is not configured."
            }

        if not os.path.exists(image_path):
            return {
                "success": False,
                "error": "Uploaded image was not found."
            }

        try:
            client = InferenceHTTPClient(
                api_url="https://serverless.roboflow.com",
                api_key=self.api_key
            ).configure(
                InferenceConfiguration(
                    api_key_transport="header"
                )
            )

            result = client.infer(
                image_path,
                model_id=self.MODEL_ID
            )

            if isinstance(result, list):
                predictions = []
                for item in result:
                    if isinstance(item, dict):
                        predictions.extend(
                            item.get("predictions", [])
                        )
            elif isinstance(result, dict):
                predictions = result.get("predictions", [])
            else:
                predictions = []

            counts = defaultdict(int)
            confidence_values = defaultdict(list)

            for prediction in predictions:
                confidence = float(
                    prediction.get("confidence", 0)
                )

                if confidence < self.CONFIDENCE_THRESHOLD:
                    continue

                class_name = str(
                    prediction.get("class", "Unknown")
                )

                counts[class_name] += 1
                confidence_values[class_name].append(
                    confidence
                )

            papaya_count = sum(
                count for name, count in counts.items()
                if "papaya" in name.lower()
            )

            pepper_count = sum(
                count for name, count in counts.items()
                if "black_pepper" in name.lower()
                or "black pepper" in name.lower()
            )

            if papaya_count > 0:
                average_confidence = (
                    sum(
                        value
                        for name, values in confidence_values.items()
                        if "papaya" in name.lower()
                        for value in values
                    )
                    / sum(
                        len(values)
                        for name, values in confidence_values.items()
                        if "papaya" in name.lower()
                    )
                )

                return {
                    "success": True,
                    "status": "adulterant_detected",
                    "prediction": "Papaya seeds detected",
                    "adulterant_detected": "papaya_seeds",
                    "is_adulterated": True,
                    "confidence": average_confidence,
                    "papaya_count": papaya_count,
                    "pepper_count": pepper_count,
                    "detections": dict(counts)
                }

            if pepper_count > 0:
                average_confidence = (
                    sum(
                        value
                        for name, values in confidence_values.items()
                        if "black_pepper" in name.lower()
                        or "black pepper" in name.lower()
                        for value in values
                    )
                    / sum(
                        len(values)
                        for name, values in confidence_values.items()
                        if "black_pepper" in name.lower()
                        or "black pepper" in name.lower()
                    )
                )

                return {
                    "success": True,
                    "status": "pepper_detected",
                    "prediction": "Black pepper detected; no papaya seeds detected",
                    "adulterant_detected": None,
                    "is_adulterated": False,
                    "confidence": average_confidence,
                    "papaya_count": 0,
                    "pepper_count": pepper_count,
                    "detections": dict(counts)
                }

            return {
                "success": True,
                "status": "inconclusive",
                "prediction": "No recognised objects detected",
                "adulterant_detected": None,
                "is_adulterated": False,
                "confidence": None,
                "papaya_count": 0,
                "pepper_count": 0,
                "detections": dict(counts)
            }

        except Exception:
            import logging
            logging.exception("Roboflow black pepper inference failed")

            return {
                "success": False,
                "error": "Black pepper image analysis failed. Check the API connection and try again."
            }


black_pepper_detector = BlackPepperDetector()
