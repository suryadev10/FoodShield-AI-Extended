"""
Generate sample data for testing the Food Adulteration Detection System.
Creates synthetic food sample images and trains ML models.
"""

import cv2
import numpy as np
import os
from pathlib import Path
from config import UPLOAD_FOLDER, FOOD_CATEGORIES
from ml.detector import detector


def generate_synthetic_image(food_category, is_adulterated, index):
    """
    Generate a synthetic food sample image for testing.
    
    Args:
        food_category: str - 'milk', 'turmeric', or 'black_pepper'
        is_adulterated: bool - whether sample is adulterated
        index: int - image index
    
    Returns:
        numpy array - generated image
    """
    # Base colors for each food category
    base_colors = {
        'milk': (240, 240, 240),       # White-ish
        'turmeric': (255, 165, 0),     # Orange-yellow
        'black_pepper': (50, 50, 50)   # Dark grey/black
    }
    
    # Adulterant effect colors
    adulterant_effects = {
        'milk': (200, 150, 100),       # Starch-like
        'turmeric': (150, 100, 50),    # Filler-like
        'black_pepper': (100, 150, 100) # Papaya seed-like
    }
    
    base_color = base_colors.get(food_category, (128, 128, 128))
    img_size = (400, 400, 3)
    
    # Create base image
    image = np.full(img_size, base_color, dtype=np.uint8)
    
    # Add noise
    noise = np.random.normal(0, 15, img_size).astype(np.uint8)
    image = cv2.add(image, noise)
    
    if is_adulterated:
        # Add adulterant visual effect (different color patches)
        effect_color = adulterant_effects.get(food_category, (100, 100, 100))
        num_patches = np.random.randint(3, 8)
        for _ in range(num_patches):
            x = np.random.randint(0, 400)
            y = np.random.randint(0, 400)
            w = np.random.randint(20, 60)
            h = np.random.randint(20, 60)
            cv2.rectangle(image, (x, y), (x+w, y+h), effect_color, -1)
    
    # Add some texture
    for _ in range(20):
        x = np.random.randint(0, 400)
        y = np.random.randint(0, 400)
        cv2.circle(image, (x, y), np.random.randint(2, 8), (255, 255, 255), -1)
    
    return image


def create_training_data():
    """
    Create synthetic training data for all food categories.
    """
    training_dir = Path('training_data')
    training_dir.mkdir(exist_ok=True)
    
    X = []
    y = []
    categories = []
    
    for food_category in FOOD_CATEGORIES.keys():
        cat_dir = training_dir / food_category
        cat_dir.mkdir(exist_ok=True)
        
        # Generate pure samples
        for i in range(50):
            img = generate_synthetic_image(food_category, False, i)
            filename = cat_dir / f"pure_{i}.jpg"
            cv2.imwrite(str(filename), img)
            
            features = detector.extract_features(filename)
            if features is not None:
                X.append(features)
                y.append(0)  # Pure
                categories.append(food_category)
        
        # Generate adulterated samples
        for i in range(50):
            img = generate_synthetic_image(food_category, True, i)
            filename = cat_dir / f"adulterated_{i}.jpg"
            cv2.imwrite(str(filename), img)
            
            features = detector.extract_features(filename)
            if features is not None:
                X.append(features)
                y.append(1)  # Adulterated
                categories.append(food_category)
    
    print(f"Generated {len(X)} training samples across {len(FOOD_CATEGORIES)} categories")
    return np.array(X), np.array(y), categories


def train_models():
    """
    Train ML models for each food category using synthetic data.
    """
    print("Starting model training...")
    
    for food_category in FOOD_CATEGORIES.keys():
        print(f"\nTraining models for {food_category}...")
        
        X_cat = []
        y_cat = []
        
        cat_dir = Path('training_data') / food_category
        
        # Load pure samples
        for i in range(50):
            filename = cat_dir / f"pure_{i}.jpg"
            if filename.exists():
                features = detector.extract_features(str(filename))
                if features is not None:
                    X_cat.append(features)
                    y_cat.append(0)
        
        # Load adulterated samples
        for i in range(50):
            filename = cat_dir / f"adulterated_{i}.jpg"
            if filename.exists():
                features = detector.extract_features(str(filename))
                if features is not None:
                    X_cat.append(features)
                    y_cat.append(1)
        
        if len(X_cat) > 0:
            X_cat = np.array(X_cat)
            y_cat = np.array(y_cat)
            
            results = detector.train_model(food_category, X_cat, y_cat)
            print(f"  Results: {results}")
        else:
            print(f"  No training data for {food_category}")
    
    print("\nModel training complete!")


if __name__ == '__main__':
    print("=" * 60)
    print("Sample Data Generator for Food Adulteration Detector")
    print("=" * 60)
    
    # Create training data
    X, y, categories = create_training_data()
    
    # Train models
    train_models()
    
    print("\n" + "=" * 60)
    print("Setup complete! You can now run: python app.py")
    print("=" * 60)
