import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

SECRET_KEY = os.environ.get("SECRET_KEY", "dev-only-change-this-key")
DEBUG = os.environ.get("FLASK_DEBUG", "False").lower() == "true"
HOST = "0.0.0.0"
PORT = 5000

UPLOAD_FOLDER = BASE_DIR / "uploads"
MAX_CONTENT_LENGTH = 16 * 1024 * 1024
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "bmp", "webp"}

REPORTS_FOLDER = BASE_DIR / "reports"

DATABASE_PATH = BASE_DIR / "database" / "food_adulteration.db"
SCHEMA_PATH = BASE_DIR / "database" / "schema.sql"

MODEL_PATH = BASE_DIR / "ml" / "models"
IMAGE_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.7

FOOD_CATEGORIES = {
    "milk": {
        "name": "Milk",
        "adulterants": ["starch", "hydrogen_peroxide", "sodium_hypochlorite", "urea", "detergent"],
        "common_adulterant": "starch"
    },
    "turmeric": {
        "name": "Turmeric Powder",
        "adulterants": ["chickpea_flour", "food_colouring", "starch", "metanil_yellow", "sudan_red"],
        "common_adulterant": "chickpea_flour"
    },
    "black_pepper": {
        "name": "Black Pepper",
        "adulterants": ["papaya_seeds", "foreign_materials", "dried_papaya_seeds", "black_berries"],
        "common_adulterant": "papaya_seeds"
    },
    "red_chilli": {
        "name": "Red Chilli Powder",
        "adulterants": ["wood_sawdust", "wheat_bran", "rice_hulls", "low_grade_chilli", "brick_powder", "artificial_colour"],
        "common_adulterant": "wood_sawdust"
    },
    "cinnamon": {
        "name": "Cinnamon Powder",
        "adulterants": ["peanut_shell", "walnut_shell", "wood_sawdust"],
        "common_adulterant": "wood_sawdust"
    },
    "butter": {
        "name": "Butter",
        "adulterants": ["vanaspati", "margarine", "starch", "artificial_colour", "excess_moisture"],
        "common_adulterant": "vanaspati"
    },
    "honey": {
        "name": "Honey",
        "adulterants": ["sugar_syrup", "invert_sugar", "high_fructose_corn_syrup"],
        "common_adulterant": "sugar_syrup",
        "input_modality": "hyperspectral_csv"
    }
}

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
REPORTS_FOLDER.mkdir(parents=True, exist_ok=True)
MODEL_PATH.mkdir(parents=True, exist_ok=True)
(BASE_DIR / "database").mkdir(parents=True, exist_ok=True)
