"""
Independent training and evaluation pipeline for the Butter adulteration model.

Reads genuine, labelled butter images from dataset/butter/, extracts
butter-specific colour, gloss, and texture features (ml.butter_features),
evaluates candidate classifiers using stratified cross-validation and a
stratified holdout split, and saves the trained bundle to:
    ml/models/butter_adulteration_model.joblib

Does not modify or touch any of the five existing FoodShield AI models.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml.butter_features import FEATURE_VERSION, extract_features

DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset" / "butter"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "butter_adulteration_model.joblib"
DEFAULT_REPORT_PATH = Path(__file__).resolve().parent / "models" / "butter_evaluation_report.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_SAMPLES_PER_CLASS = 10


def discover_butter_samples(dataset_dir):
    """Discover genuine labelled butter images under dataset/butter/<label>/."""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Butter dataset directory not found: {dataset_dir}"
        )

    samples = []
    for class_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        label = class_dir.name.strip().lower().replace(" ", "_")
        for file_path in sorted(class_dir.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((file_path, label))

    if not samples:
        raise ValueError(
            f"No labelled butter images found under {dataset_dir}. "
            "Place genuine labelled images in class subfolders (e.g. pure/, adulterated/)."
        )

    class_counts = {}
    for _, label in samples:
        class_counts[label] = class_counts.get(label, 0) + 1

    if len(class_counts) < 2:
        raise ValueError(
            f"At least 2 distinct butter classes are required; found only: {list(class_counts)}"
        )

    underpopulated = {
        label: count for label, count in class_counts.items()
        if count < MIN_SAMPLES_PER_CLASS
    }
    if underpopulated:
        raise ValueError(
            f"Each butter class requires at least {MIN_SAMPLES_PER_CLASS} genuine samples; "
            f"insufficient counts: {underpopulated}"
        )

    return samples, class_counts


def build_feature_matrix(samples):
    """Extract butter-specific features for every valid labelled image."""
    features = []
    labels = []
    skipped = []

    for image_path, label in samples:
        try:
            vec = extract_features(image_path)
            features.append(vec)
            labels.append(label)
        except Exception as err:
            skipped.append({"path": str(image_path), "error": str(err)})

    if not features:
        raise RuntimeError("Feature extraction failed for all butter images.")

    return np.vstack(features), np.asarray(labels), skipped


def train_and_evaluate(dataset_dir=DEFAULT_DATASET_DIR,
                       model_path=DEFAULT_MODEL_PATH,
                       report_path=DEFAULT_REPORT_PATH,
                       test_size=0.2,
                       random_state=42):
    """Train, cross-validate, evaluate on holdout split, and save Butter model."""
    samples, class_counts = discover_butter_samples(dataset_dir)
    X, y, skipped = build_feature_matrix(samples)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    candidates = {
        "rbf_svm": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                C=2.0,
                gamma="scale",
                probability=True,
                class_weight="balanced",
                random_state=random_state,
            )),
        ]),
        "random_forest": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(
                n_estimators=250,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            )),
        ]),
    }

    min_train_count = min(
        int(np.sum(y_train == cls)) for cls in np.unique(y_train)
    )
    n_splits = max(2, min(5, min_train_count))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    cv_summary = {}
    best_name = None
    best_score = -1.0

    for name, pipeline in candidates.items():
        scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="f1_macro"
        )
        mean_score = float(np.mean(scores))
        cv_summary[name] = {
            "f1_macro_mean": round(mean_score, 4),
            "f1_macro_std": round(float(np.std(scores)), 4),
            "folds": n_splits,
        }
        if mean_score > best_score:
            best_score = mean_score
            best_name = name

    best_pipeline = candidates[best_name]
    best_pipeline.fit(X_train, y_train)

    y_pred = best_pipeline.predict(X_test)
    classes = list(best_pipeline.classes_)
    metrics = {
        "selected_model": best_name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=classes).tolist(),
        "classes": classes,
        "classification_report": classification_report(
            y_test, y_pred, labels=classes, output_dict=True, zero_division=0
        ),
        "cv_summary": cv_summary,
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "class_counts": class_counts,
        "skipped_images": skipped,
    }

    if hasattr(best_pipeline, "predict_proba"):
        probs = best_pipeline.predict_proba(X_test)
        try:
            if len(classes) == 2:
                metrics["roc_auc"] = round(float(roc_auc_score(y_test == classes[1], probs[:, 1])), 4)
            else:
                metrics["roc_auc_ovr"] = round(float(roc_auc_score(y_test, probs, multi_class="ovr")), 4)
        except ValueError:
            pass

    # Refit selected pipeline on all genuine labelled data before saving production artifact
    best_pipeline.fit(X, y)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": best_pipeline,
        "model_name": f"Butter {best_name.upper()} Classifier",
        "feature_version": FEATURE_VERSION,
        "classes": classes,
        "metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(bundle, model_path)

    report_path = Path(report_path)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    return bundle, metrics


def main():
    parser = argparse.ArgumentParser(description="Train independent Butter adulteration detector.")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--report-path", default=str(DEFAULT_REPORT_PATH))
    args = parser.parse_args()

    _, metrics = train_and_evaluate(
        dataset_dir=args.dataset_dir,
        model_path=args.model_path,
        report_path=args.report_path,
    )
    print(f"Butter model trained: {metrics['selected_model']}")
    print(f"Holdout accuracy: {metrics['accuracy']:.4f}, macro F1: {metrics['f1_macro']:.4f}")
    print(f"Saved model bundle to: {args.model_path}")
    print(f"Saved evaluation report to: {args.report_path}")


if __name__ == "__main__":
    main()
