import os
from collections import defaultdict
from inference_sdk import InferenceHTTPClient, InferenceConfiguration

API_KEY = os.environ.get("ROBOFLOW_API_KEY")
IMAGE_PATH = "test_papaya.jpg"
MODEL_ID = "pepper-adulteration-detection/1"
CONFIDENCE_THRESHOLD = 0.25

if not API_KEY:
    raise ValueError("ROBOFLOW_API_KEY is not configured.")

if not os.path.exists(IMAGE_PATH):
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=API_KEY
).configure(
    InferenceConfiguration(api_key_transport="header")
)

print("\nAnalysing black pepper image...")

result = client.infer(IMAGE_PATH, model_id=MODEL_ID)

# Handle the usual Roboflow prediction response
if isinstance(result, list):
    predictions = []
    for item in result:
        if isinstance(item, dict):
            predictions.extend(item.get("predictions", []))
elif isinstance(result, dict):
    predictions = result.get("predictions", [])
else:
    predictions = []

counts = defaultdict(int)
confidence_values = defaultdict(list)

for prediction in predictions:
    confidence = float(prediction.get("confidence", 0))
    if confidence < CONFIDENCE_THRESHOLD:
        continue

    class_name = str(prediction.get("class", "Unknown"))
    counts[class_name] += 1
    confidence_values[class_name].append(confidence)

print("\n========== FOODSHIELD AI ==========")
print("BLACK PEPPER ANALYSIS")
print("----------------------------------")

if not counts:
    print("No objects detected above the confidence threshold.")
else:
    for class_name, count in counts.items():
        avg = sum(confidence_values[class_name]) / count
        print(f"{class_name}: {count}")
        print(f"Average confidence: {avg:.1%}")
        print("----------------------------------")

papaya_count = sum(
    count for name, count in counts.items()
    if "papaya" in name.lower()
)

pepper_count = sum(
    count for name, count in counts.items()
    if "black_pepper" in name.lower() or "black pepper" in name.lower()
)

if papaya_count > 0:
    print("RESULT: Papaya seeds detected.")
    print("This is a preliminary adulteration warning.")
elif pepper_count > 0:
    print("RESULT: Black pepper detected.")
    print("No papaya seeds detected in this image.")
    print("This does NOT prove the sample is pure.")
else:
    print("RESULT: Inconclusive. Please test another image.")

print("==================================")
