"""
Independent training, group-aware validation, explainability, and export pipeline
for the Butter adulteration model.

Reads genuine, labelled butter images from dataset/butter/, extracts
butter-specific colour, gloss, and texture features (ml.butter_features),
performs group-aware splitting when sample/batch metadata is provided
(dataset/butter/metadata/samples.csv), evaluates candidate classifiers,
computes permutation feature importance, and saves:
    ml/models/butter_adulteration_model.joblib
    ml/models/butter_evaluation_report.json
    ml/models/butter_feature_config.json
    ml/models/butter_model_metadata.json

Does not modify or touch any of the five existing FoodShield AI models.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml.butter_features import (
    FEATURE_LENGTH,
    FEATURE_VERSION,
    GLCM_LEVELS,
    ROI_FRACTION,
    WORKING_SIZE,
    extract_features,
)

DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset" / "butter"
MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "butter_adulteration_model.joblib"
DEFAULT_REPORT_PATH = MODELS_DIR / "butter_evaluation_report.json"
DEFAULT_FEATURE_CONFIG_PATH = MODELS_DIR / "butter_feature_config.json"
DEFAULT_METADATA_PATH = MODELS_DIR / "butter_model_metadata.json"

NON_CLASS_DIRS = {"raw", "processed", "metadata", "ftir"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_SAMPLES_PER_CLASS = 10

FEATURE_NAMES = (
    [f"lab_{ch}_{stat}" for ch in ("L", "a", "b") for stat in ("mean", "std", "skew")]
    + [f"hsv_{ch}_{stat}" for ch in ("H", "S", "V") for stat in ("mean", "std", "skew")]
    + [f"lab_a_hist_bin_{i}" for i in range(16)]
    + [f"lab_b_hist_bin_{i}" for i in range(16)]
    + [f"hsv_h_hist_bin_{i}" for i in range(16)]
    + ["specular_highlight_ratio", "bright_pixel_ratio", "value_dynamic_range"]
    + ["sobel_mean", "sobel_std", "sobel_p90", "sobel_high_edge_ratio", "laplacian_var"]
    + [f"lbp_uniform_bin_{i}" for i in range(10)]
    + [f"glcm_0deg_{s}" for s in ("contrast", "homogeneity", "energy", "correlation")]
    + [f"glcm_90deg_{s}" for s in ("contrast", "homogeneity", "energy", "correlation")]
)


def _load_sample_groups(dataset_dir):
    csv_path = Path(dataset_dir) / "metadata" / "samples.csv"
    if not csv_path.exists():
        return {}
    mapping = {}
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row.get("filename") or "").strip()
            grp = (row.get("batch_id") or row.get("sample_id") or "").strip()
            if key and grp:
                mapping[key] = grp
    return mapping


def discover_butter_samples(dataset_dir):
    """Discover genuine labelled butter images under dataset/butter/<label>/."""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Butter dataset directory not found: {dataset_dir}")

    group_map = _load_sample_groups(dataset_dir)
    samples = []

    for class_dir in sorted(
        p for p in dataset_dir.iterdir()
        if p.is_dir() and p.name not in NON_CLASS_DIRS
    ):
        label = class_dir.name.strip().lower().replace(" ", "_")
        for file_path in sorted(class_dir.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
                rel = str(file_path.relative_to(dataset_dir)).replace("\\", "/")
                group_id = group_map.get(rel) or group_map.get(file_path.name)
                samples.append((file_path, label, group_id))

    if not samples:
        raise ValueError(
            f"No labelled butter images found under {dataset_dir}. "
            "Place genuine labelled images in class subfolders (e.g. pure/, adulterated/)."
        )

    class_counts = {}
    for _, label, _ in samples:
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
    groups = []
    skipped = []

    for image_path, label, group_id in samples:
        try:
            vec = extract_features(image_path)
            features.append(vec)
            labels.append(label)
            groups.append(group_id)
        except Exception as err:
            skipped.append({"path": str(image_path), "error": str(err)})

    if not features:
        raise RuntimeError("Feature extraction failed for all butter images.")

    has_groups = all(g is not None for g in groups) and len(set(groups)) >= 4
    return (
        np.vstack(features),
        np.asarray(labels),
        np.asarray(groups) if has_groups else None,
        skipped,
    )


def _compute_pure_reference_stats(X, y):
    pure_mask = np.isin(y, ["pure", "unadulterated", "genuine"])
    if not np.any(pure_mask):
        return None
    X_pure = X[pure_mask]
    return {
        "mean": X_pure.mean(axis=0).tolist(),
        "std": np.maximum(X_pure.std(axis=0), 1e-6).tolist(),
        "sample_count": int(np.sum(pure_mask)),
    }


def train_and_evaluate(dataset_dir=DEFAULT_DATASET_DIR,
                       model_path=DEFAULT_MODEL_PATH,
                       report_path=DEFAULT_REPORT_PATH,
                       feature_config_path=DEFAULT_FEATURE_CONFIG_PATH,
                       metadata_path=DEFAULT_METADATA_PATH,
                       test_size=0.2,
                       random_state=42):
    """Train, validate (group-aware when metadata exists), explain, and save Butter model."""
    samples, class_counts = discover_butter_samples(dataset_dir)
    X, y, groups, skipped = build_feature_matrix(samples)

    if groups is not None:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(X, y, groups))
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        groups_train = groups[train_idx]
        split_strategy = "GroupShuffleSplit"
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )
        groups_train = None
        split_strategy = "StratifiedTrainTestSplit"

    min_train_count = min(int(np.sum(y_train == cls)) for cls in np.unique(y_train))
    n_splits = max(2, min(5, min_train_count))
    calib_cv = max(2, min(3, min_train_count))

    candidates = {
        "rbf_svm": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", CalibratedClassifierCV(
                SVC(kernel="rbf", C=2.0, gamma="scale", class_weight="balanced", random_state=random_state),
                cv=calib_cv,
                ensemble=False,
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
        "hist_gradient_boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                max_depth=5,
                random_state=random_state,
            )),
        ]),
    }

    if groups_train is not None and len(set(groups_train)) >= n_splits:
        cv = StratifiedGroupKFold(n_splits=n_splits)
        cv_groups = groups_train
        cv_strategy = "StratifiedGroupKFold"
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        cv_groups = None
        cv_strategy = "StratifiedKFold"

    cv_summary = {}
    best_name = None
    best_score = -1.0

    for name, pipeline in candidates.items():
        scores = cross_val_score(
            pipeline, X_train, y_train, groups=cv_groups, cv=cv, scoring="f1_macro"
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
    classes = [str(c) for c in best_pipeline.classes_]

    perm = permutation_importance(
        best_pipeline, X_test, y_test, n_repeats=10, random_state=random_state, scoring="f1_macro"
    )
    top_indices = np.argsort(perm.importances_mean)[::-1][:10]
    top_features = [
        {
            "feature": FEATURE_NAMES[i],
            "importance_mean": round(float(perm.importances_mean[i]), 5),
            "importance_std": round(float(perm.importances_std[i]), 5),
        }
        for i in top_indices
    ]

    metrics = {
        "selected_model": best_name,
        "split_strategy": split_strategy,
        "cv_strategy": cv_strategy,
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
        "top_permutation_features": top_features,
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

    best_pipeline.fit(X, y)
    trained_at = datetime.now(timezone.utc).isoformat()
    pure_stats = _compute_pure_reference_stats(X, y)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": best_pipeline,
        "model_name": f"Butter {best_name.upper()} Classifier",
        "feature_version": FEATURE_VERSION,
        "feature_names": FEATURE_NAMES,
        "pure_reference_stats": pure_stats,
        "classes": classes,
        "metrics": metrics,
        "trained_at": trained_at,
    }
    joblib.dump(bundle, model_path)

    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    feature_config = {
        "feature_version": FEATURE_VERSION,
        "feature_length": FEATURE_LENGTH,
        "working_size": WORKING_SIZE,
        "roi_fraction": ROI_FRACTION,
        "glcm_levels": GLCM_LEVELS,
        "feature_names": FEATURE_NAMES,
    }
    with open(feature_config_path, "w", encoding="utf-8") as fh:
        json.dump(feature_config, fh, indent=2)

    metadata = {
        "category": "butter",
        "model_name": bundle["model_name"],
        "selected_algorithm": best_name,
        "feature_version": FEATURE_VERSION,
        "classes": classes,
        "training_samples_total": int(len(y)),
        "class_counts": class_counts,
        "holdout_accuracy": metrics["accuracy"],
        "holdout_f1_macro": metrics["f1_macro"],
        "trained_at": trained_at,
        "dataset_dir": str(dataset_dir),
    }
    with open(metadata_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return bundle, metrics


def main():
    parser = argparse.ArgumentParser(description="Train independent Butter adulteration detector.")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--report-path", default=str(DEFAULT_REPORT_PATH))
    parser.add_argument("--feature-config-path", default=str(DEFAULT_FEATURE_CONFIG_PATH))
    parser.add_argument("--metadata-path", default=str(DEFAULT_METADATA_PATH))
    args = parser.parse_args()

    _, metrics = train_and_evaluate(
        dataset_dir=args.dataset_dir,
        model_path=args.model_path,
        report_path=args.report_path,
        feature_config_path=args.feature_config_path,
        metadata_path=args.metadata_path,
    )
    print(f"Butter model trained: {metrics['selected_model']}")
    print(f"Holdout accuracy: {metrics['accuracy']:.4f}, macro F1: {metrics['f1_macro']:.4f}")
    print(f"Saved model bundle to: {args.model_path}")


if __name__ == "__main__":
    main()
