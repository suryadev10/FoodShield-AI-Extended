import cv2
import numpy as np


def predict(image_path):
    """
    Preliminary milk image screening using colour features.
    This is a visual heuristic, not a laboratory adulteration test.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        return {
            "status": "error",
            "message": "Could not read the uploaded image.",
            "is_adulterated": None,
            "confidence": 0
        }

    # Resize image for consistent processing
    image = cv2.resize(image, (400, 400))

    # Focus on the central region to reduce background influence
    h, w = image.shape[:2]
    roi = image[int(h * 0.25):int(h * 0.75),
                int(w * 0.25):int(w * 0.75)]

    # Convert to HSV and LAB colour spaces
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)

    # Calculate average colour measurements
    saturation = float(np.mean(hsv[:, :, 1]))
    brightness = float(np.mean(hsv[:, :, 2]))
    yellowness = float(np.mean(lab[:, :, 2]))

    # Preliminary visual rule:
    # Higher saturation and yellow/cream tint trigger a flag.
    yellow_score = max(0, yellowness - 135)
    saturation_score = max(0, saturation - 15)

    score = (yellow_score * 1.5) + (saturation_score * 0.8)

    suspected = score > 15

    if suspected:
        status = "suspected_adulterated"
        message = (
            "Unusual yellowish colour detected. "
            "Further chemical testing is recommended."
        )
    else:
        status = "not_flagged"
        message = (
            "No strong unusual colour detected. "
            "This does not confirm that the milk is pure."
        )

    # This score represents the heuristic flag strength,
    # NOT the probability that milk is adulterated.
    confidence = min(95, max(50, int(50 + score)))

    return {
        "status": status,
        "is_adulterated": suspected,
        "confidence": confidence,
        "adulteration_percentage": None,
        "message": message,
        "detector": "milk_colour_screening",
        "features": {
            "average_saturation": round(saturation, 2),
            "average_brightness": round(brightness, 2),
            "yellow_colour_value": round(yellowness, 2),
            "visual_score": round(score, 2)
        }
    }
