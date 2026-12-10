import os
import cv2
import numpy as np
from pathlib import Path
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

from config import FOOD_CATEGORIES, IMAGE_SIZE, MODEL_PATH, CONFIDENCE_THRESHOLD


class FoodAdulterationDetector:
    """
    ML-based food adulteration detection module.
    Supports image feature extraction and classification using SVM and Random Forest.
    """

    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.model_loaded = False
        self.image_size = IMAGE_SIZE

    def extract_features(self, image_path):
        """
        Extract visual features from food sample image.
        Returns feature vector suitable for ML classification.
        """
        try:
            # Read image
            image = cv2.imread(str(image_path))
            if image is None:
                return None

            # Resize to standard size
            image = cv2.resize(image, self.image_size)

            # Convert to different color spaces for feature extraction
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            features = []

            # Color histogram features (HSV)
            for channel in range(3):
                hist = cv2.calcHist([hsv], [channel], None, [256], [0, 256])
                hist = hist.flatten() / (hist.sum() + 1e-7)  # Normalize
                features.extend(hist[:64])  # Take first 64 bins per channel

            # Gray scale histogram
            gray_hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            gray_hist = gray_hist.flatten() / (gray_hist.sum() + 1e-7)
            features.extend(gray_hist[:64])

            # Texture features using Laplacian variance (edge detection)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            features.append(laplacian_var)

            # Mean and std of each channel
            for channel in range(3):
                features.append(np.mean(image[:, :, channel]))
                features.append(np.std(image[:, :, channel]))

            # HSV mean and std
            for channel in range(3):
                features.append(np.mean(hsv[:, :, channel]))
                features.append(np.std(hsv[:, :, channel]))

            # Contrast and brightness
            features.append(np.mean(gray))
            features.append(np.std(gray))

            return np.array(features)

        except Exception as e:
            print(f"Feature extraction error: {e}")
            return None

    def train_model(self, food_category, X, y):
        """
        Train ML models for a specific food category.
        X: feature matrix, y: labels (0=pure, 1=adulterated)
        """
        if len(X) == 0 or len(y) == 0:
            print(f"No training data for {food_category}")
            return

        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )

        # Train SVM
        svm_model = SVC(probability=True, kernel='rbf', C=1.0, random_state=42)
        svm_model.fit(X_train, y_train)
        svm_pred = svm_model.predict(X_test)
        svm_acc = accuracy_score(y_test, svm_pred)

        # Train Random Forest
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)
        rf_pred = rf_model.predict(X_test)
        rf_acc = accuracy_score(y_test, rf_pred)

        # Store models and scalers
        self.models[food_category] = {
            'svm': svm_model,
            'random_forest': rf_model
        }
        self.scalers[food_category] = scaler

        # Save to disk
        MODEL_PATH.mkdir(parents=True, true=True)
        joblib.dump(svm_model, MODEL_PATH / f"{food_category}_svm.pkl")
        joblib.dump(rf_model, MODEL_PATH / f"{food_category}_rf.pkl")
        joblib.dump(scaler, MODEL_PATH / f"{food_category}_scaler.pkl")

        print(f"Models trained for {food_category}: SVM={svm_acc:.2f}, RF={rf_acc:.2f}")

        return {
            'svm_accuracy': svm_acc,
            'rf_accuracy': rf_acc,
            'classification_report': classification_report(y_test, rf_pred)
        }

    def load_models(self, food_category):
        """
        Load pre-trained models for a food category from disk.
        """
        model_dir = Path(MODEL_PATH)
        svm_path = model_dir / f"{food_category}_svm.pkl"
        rf_path = model_dir / f"{food_category}_rf.pkl"
        scaler_path = model_dir / f"{food_category}_scaler.pkl"

        if svm_path.exists() and rf_path.exists() and scaler_path.exists():
            self.models[food_category] = {
                'svm': joblib.load(svm_path),
                'random_forest': joblib.load(rf_path)
            }
            self.scalers[food_category] = joblib.load(scaler_path)
            self.model_loaded = True
            return True
        return False

    def predict(self, food_category, image_path, model_type='random_forest'):
        """
        Predict whether a food sample is adulterated.
        Returns prediction dict with result, confidence, and details.
        """
        if food_category not in self.models:
            if not self.load_models(food_category):
                return {
                    'prediction': 'unknown',
                    'confidence': 0.0,
                    'is_adulterated': False,
                    'error': f'No model available for {food_category}',
                    'confidence_breakdown': {}
                }

        # Extract features
        features = self.extract_features(image_path)
        if features is None:
            return {
                'prediction': 'error',
                'confidence': 0.0,
                'is_adulterated': False,
                'error': 'Feature extraction failed',
                'confidence_breakdown': {}
            }

        # Reshape for prediction
        features = features.reshape(1, -1)

        # Scale features
        scaler = self.scalers.get(food_category)
        if scaler:
            features = scaler.transform(features)
        else:
            # If no scaler, try with default scaling
            features = features / (np.max(np.abs(features)) + 1e-7)

        # Get model
        model = self.models[food_category].get(model_type)
        if model is None:
            # Fallback to available model
            for available_model in self.models[food_category]:
                model = self.models[food_category][available_model]
                model_type = available_model
                break

        if model is None:
            return {
                'prediction': 'error',
                'confidence': 0.0,
                'is_adulterated': False,
                'error': f'Model {model_type} not found',
                'confidence_breakdown': {}
            }

        # Predict
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]

        # Get confidence (max probability)
        confidence = float(max(probabilities))

        # Determine adulterant based on food category
        adulterant = None
        if prediction == 1 and food_category in FOOD_CATEGORIES:
            adulterant = FOOD_CATEGORIES[food_category]['common_adulterant']

        # Get confidence breakdown
        confidence_breakdown = {}
        for i, (class_name, prob) in enumerate(zip(['pure', 'adulterated'], probabilities)):
            confidence_breakdown[class_name] = float(prob)

        return {
            'prediction': 'adulterated' if prediction == 1 else 'pure',
            'confidence': confidence,
            'is_adulterated': bool(prediction == 1),
            'adulterant_detected': adulterant,
            'model_used': model_type,
            'confidence_breakdown': confidence_breakdown,
            'probabilities': {
                'pure': float(probabilities[0]) if len(probabilities) > 0 else 0.0,
                'adulterated': float(probabilities[1]) if len(probabilities) > 1 else 0.0
            }
        }

    def predict_all_models(self, food_category, image_path):
        """
        Run prediction using all available models for a food category.
        Returns combined results.
        """
        results = {}
        for model_type in ['svm', 'random_forest']:
            result = self.predict(food_category, image_path, model_type)
            results[model_type] = result
        return results


# Global detector instance
detector = FoodAdulterationDetector()