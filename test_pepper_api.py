import os
from inference_sdk import InferenceHTTPClient, InferenceConfiguration

api_key = os.environ.get("ROBOFLOW_API_KEY")

if not api_key:
    raise ValueError("ROBOFLOW_API_KEY is not set.")

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=api_key
).configure(
    InferenceConfiguration(api_key_transport="header")
)

image_path = "test_pepper.jpg"

if not os.path.exists(image_path):
    raise FileNotFoundError(
        "Place a black pepper image named test_pepper.jpg in this folder."
    )

result = client.infer(
    image_path,
    model_id="pepper-adulteration-detection/1"
)

print("\n===== PEPPER DETECTION RESULTS =====")
print(result)
