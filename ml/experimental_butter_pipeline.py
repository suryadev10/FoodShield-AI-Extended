"""
Experimental Butter adulterant-material recognition pipeline (isolated from pure-butter auth).

Purpose & Scientific Boundaries:
  - Designed strictly for adulterant-only material recognition when pure-butter
    reference data is unavailable (e.g., margarine, vanaspati, palm_oil, coconut_oil).
  - CANNOT distinguish pure butter from adulterated butter and MUST NEVER be used
    for butter authentication or routed into health-risk fusion.
  - Uses group-aware splitting (GroupShuffleSplit / StratifiedGroupKFold),
    SHA-256 exact duplicate removal, perceptual dHash near-duplicate reporting,
    multi-class material classification, and an out-of-distribution (One-Class SVM)
    rejection gate so unseen or ambiguous inputs resolve to `inconclusive`.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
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
from sklearn.svm import OneClassSVM, SVC

from ml.butter_features import (
    FEATURE_LENGTH,
    FEATURE_VERSION,
    GLCM_LEVELS,
    ROI_FRACTION,
    WORKING_SIZE,
    extract_features,
)

EXPERIMENTAL_STATUS_TEXT = (
    "Experimental adulterant recognition \u2014 not validated for butter authentication."
)

DEFAULT_DATASET_DIR = (
    Path(__file__).resolve().parent.parent / "dataset" / "butter" / "experimental_adulterants"
)
MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "experimental_butter_adulterant_model.joblib"
DEFAULT_REPORT_PATH = MODELS_DIR / "experimental_butter_evaluation_report.json"
DEFAULT_FEATURE_CONFIG_PATH = MODELS_DIR / "experimental_butter_feature_config.json"
DEFAULT_METADATA_PATH = MODELS_DIR / "experimental_butter_model_metadata.json"

DISALLOWED_PURE_LABELS = {"pure", "unadulterated", "genuine", "pure_butter", "real_butter"}
NON_CLASS_DIRS = {"raw", "processed", "metadata", "ftir"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEFAULT_MIN_SAMPLES_PER_CLASS = 20
DEFAULT_MIN_BATCHES_PER_CLASS = 5
DEFAULT_CONFIDENCE_THRESHOLD = 0.65
DEFAULT_MIN_MARGIN = 0.12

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


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _dhash_image(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bit)
    return f"{val:016x}"


def _load_batch_metadata(dataset_dir):
    for candidate in (
        Path(dataset_dir) / "metadata" / "samples.csv",
        Path(dataset_dir).parent / "metadata" / "samples.csv",
    ):
        if candidate.exists():
            mapping = {}
            with open(candidate, "r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    key = (row.get("filename") or "").strip()
                    grp = (row.get("batch_id") or row.get("sample_id") or "").strip()
                    if key and grp:
                        mapping[key] = grp
            if mapping:
                return mapping
    return {}


def discover_experimental_adulterant_samples(
    dataset_dir=DEFAULT_DATASET_DIR,
    min_samples_per_class=DEFAULT_MIN_SAMPLES_PER_CLASS,
    min_batches_per_class=DEFAULT_MIN_BATCHES_PER_CLASS,
):
    """Discover, validate, and deduplicate adulterant-only image samples."""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Experimental adulterant directory not found: {dataset_dir}")

    batch_map = _load_batch_metadata(dataset_dir)
    seen_sha = {}
    dhash_groups = {}
    corrupted = []
    exact_duplicates_removed = []
    samples = []

    class_dirs = sorted(
        p for p in dataset_dir.iterdir()
        if p.is_dir() and p.name not in NON_CLASS_DIRS
    )

    for class_dir in class_dirs:
        label = class_dir.name.strip().lower().replace(" ", "_")
        if label in DISALLOWED_PURE_LABELS:
            raise ValueError(
                f"Disallowed label '{label}' in adulterant-only experimental dataset. "
                "Pure-butter authentication belongs in the standard Butter pipeline."
            )

        for file_path in sorted(class_dir.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            img = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                corrupted.append(str(file_path))
                continue

            digest = _sha256_file(file_path)
            if digest in seen_sha:
                prev_path, prev_label = seen_sha[digest]
                if prev_label != label:
                    raise ValueError(
                        f"Identical image assigned to conflicting classes: "
                        f"{prev_path} ({prev_label}) vs {file_path} ({label})"
                    )
                exact_duplicates_removed.append(str(file_path))
                continue

            seen_sha[digest] = (str(file_path), label)
            phash = _dhash_image(img)
            dhash_groups.setdefault(phash, []).append(str(file_path))

            rel = str(file_path.relative_to(dataset_dir)).replace("\\", "/")
            group_id = batch_map.get(rel) or batch_map.get(file_path.name)
            samples.append((file_path, label, group_id))

    if not samples:
        raise ValueError(
            f"No valid adulterant images found under {dataset_dir}. "
            f"Require >=2 adulterant classes with >= {min_samples_per_class} images each."
        )

    class_counts = {}
    class_batches = {}
    for _, label, grp in samples:
        class_counts[label] = class_counts.get(label, 0) + 1
        if grp is not None:
            class_batches.setdefault(label, set()).add(grp)

    if len(class_counts) < 2:
        raise ValueError(
            "Experimental multi-class adulterant recognition requires >= 2 distinct "
            f"adulterant classes; found: {list(class_counts)}"
        )

    underpopulated = {k: v for k, v in class_counts.items() if v < min_samples_per_class}
    if underpopulated:
        raise ValueError(
            f"Insufficient samples per class (minimum {min_samples_per_class}): {underpopulated}"
        )

    all_grouped = all(grp is not None for _, _, grp in samples)
    if all_grouped:
        insufficient_batches = {
            lbl: len(class_batches.get(lbl, set()))
            for lbl in class_counts
            if len(class_batches.get(lbl, set())) < min_batches_per_class
        }
        if insufficient_batches:
            raise ValueError(
                f"Insufficient independent batches per class (minimum {min_batches_per_class}): "
                f"{insufficient_batches}"
            )

    near_duplicate_groups = [paths for paths in dhash_groups.values() if len(paths) > 1]
    audit = {
        "class_counts": class_counts,
        "corrupted_skipped": corrupted,
        "exact_duplicates_removed": exact_duplicates_removed,
        "near_duplicate_groups": near_duplicate_groups,
        "grouped_by_batch": all_grouped,
        "batches_per_class": {k: len(v) for k, v in class_batches.items()} if all_grouped else {},
    }
    return samples, audit


def build_experimental_feature_matrix(samples):
    """Extract 92-dim Butter visual features for each validated adulterant sample."""
    X_list, y_list, g_list, skipped = [], [], [], []
    for path, label, grp in samples:
        try:
            X_list.append(extract_features(path))
            y_list.append(label)
            g_list.append(grp)
        except Exception as err:
            skipped.append({"path": str(path), "error": str(err)})

    if not X_list:
        raise RuntimeError("Feature extraction failed for all adulterant samples.")

    has_groups = all(g is not None for g in g_list) and len(set(g_list)) >= 4
    return (
        np.vstack(X_list),
        np.asarray(y_list),
        np.asarray(g_list) if has_groups else None,
        skipped,
    )


def train_experimental_adulterant_model(
    dataset_dir=DEFAULT_DATASET_DIR,
    model_path=DEFAULT_MODEL_PATH,
    report_path=DEFAULT_REPORT_PATH,
    feature_config_path=DEFAULT_FEATURE_CONFIG_PATH,
    metadata_path=DEFAULT_METADATA_PATH,
    min_samples_per_class=DEFAULT_MIN_SAMPLES_PER_CLASS,
    min_batches_per_class=DEFAULT_MIN_BATCHES_PER_CLASS,
    confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
    min_margin=DEFAULT_MIN_MARGIN,
    ood_nu=0.05,
    test_size=0.25,
    random_state=42,
):
    """Train multi-class adulterant recognizer + OOD rejection gate and save experimental artifacts."""
    samples, audit = discover_experimental_adulterant_samples(
        dataset_dir=dataset_dir,
        min_samples_per_class=min_samples_per_class,
        min_batches_per_class=min_batches_per_class,
    )
    X, y, groups, skipped = build_experimental_feature_matrix(samples)

    if groups is not None:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(X, y, groups))
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        groups_train, groups_test = groups[train_idx], groups[test_idx]
        overlap = set(groups_train.tolist()) & set(groups_test.tolist())
        if overlap:
            raise RuntimeError(f"Group split leaked batches across train/test: {overlap}")
        split_strategy = "GroupShuffleSplit"
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )
        groups_train = None
        groups_test = None
        split_strategy = "StratifiedTrainTestSplit"

    if len(np.unique(y_test)) < 2:
        raise ValueError("Holdout split does not contain all classes; provide more batches/samples.")

    min_train_count = min(int(np.sum(y_train == c)) for c in np.unique(y_train))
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
                n_estimators=200,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            )),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", HistGradientBoostingClassifier(
                max_iter=150,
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
    best_name, best_score = None, -1.0
    for name, pipeline in candidates.items():
        scores = cross_val_score(pipeline, X_train, y_train, groups=cv_groups, cv=cv, scoring="f1_macro")
        mean_f1 = float(np.mean(scores))
        cv_summary[name] = {
            "f1_macro_mean": round(mean_f1, 4),
            "f1_macro_std": round(float(np.std(scores)), 4),
            "folds": n_splits,
        }
        if mean_f1 > best_score:
            best_score = mean_f1
            best_name = name

    best_pipeline = candidates[best_name]
    best_pipeline.fit(X_train, y_train)

    # Fit OOD rejection gate on training split only for unbiased holdout OOD evaluation
    ood_gate_eval = Pipeline([
        ("scaler", StandardScaler()),
        ("ocsvm", OneClassSVM(kernel="rbf", nu=ood_nu, gamma="scale")),
    ])
    ood_gate_eval.fit(X_train)

    y_pred = best_pipeline.predict(X_test)
    y_probs = best_pipeline.predict_proba(X_test)
    ood_preds = ood_gate_eval.predict(X_test)

    accepted_mask = np.ones(len(y_test), dtype=bool)
    for idx in range(len(y_test)):
        sorted_p = np.sort(y_probs[idx])[::-1]
        top_p = float(sorted_p[0])
        margin = float(sorted_p[0] - sorted_p[1]) if len(sorted_p) > 1 else top_p
        if ood_preds[idx] == -1 or top_p < confidence_threshold or margin < min_margin:
            accepted_mask[idx] = False

    classes = [str(c) for c in best_pipeline.classes_]
    cls_report = classification_report(y_test, y_pred, labels=classes, output_dict=True, zero_division=0)
    per_class = {
        c: {
            "precision": round(float(cls_report[c]["precision"]), 4),
            "recall": round(float(cls_report[c]["recall"]), 4),
            "f1": round(float(cls_report[c]["f1-score"]), 4),
            "support": int(cls_report[c]["support"]),
        }
        for c in classes if c in cls_report
    }

    metrics = {
        "experimental_notice": EXPERIMENTAL_STATUS_TEXT,
        "authenticates_butter": False,
        "selected_model": best_name,
        "split_strategy": split_strategy,
        "cv_strategy": cv_strategy,
        "group_leakage_verified": groups is not None,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "per_class_metrics": per_class,
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=classes).tolist(),
        "classes": classes,
        "cv_summary": cv_summary,
        "holdout_ood_acceptance_rate": round(float(np.mean(accepted_mask)), 4),
        "holdout_inconclusive_rate": round(float(1.0 - np.mean(accepted_mask)), 4),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "audit": audit,
        "skipped_images": skipped,
    }

    # Refit selected multi-class classifier and OOD gate on full adulterant data for export
    best_pipeline.fit(X, y)
    ood_gate = Pipeline([
        ("scaler", StandardScaler()),
        ("ocsvm", OneClassSVM(kernel="rbf", nu=ood_nu, gamma="scale")),
    ])
    ood_gate.fit(X)
    trained_at = datetime.now(timezone.utc).isoformat()

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": best_pipeline,
        "ood_gate": ood_gate,
        "model_name": f"Experimental Butter Adulterant Recognizer ({best_name.upper()})",
        "experimental": True,
        "authenticates_butter": False,
        "experimental_notice": EXPERIMENTAL_STATUS_TEXT,
        "feature_version": FEATURE_VERSION,
        "feature_names": FEATURE_NAMES,
        "classes": classes,
        "confidence_threshold": float(confidence_threshold),
        "min_margin": float(min_margin),
        "ood_nu": float(ood_nu),
        "metrics": metrics,
        "trained_at": trained_at,
    }
    joblib.dump(bundle, model_path)

    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    feature_config = {
        "experimental": True,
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
        "experimental": True,
        "authenticates_butter": False,
        "experimental_notice": EXPERIMENTAL_STATUS_TEXT,
        "model_name": bundle["model_name"],
        "selected_algorithm": best_name,
        "feature_version": FEATURE_VERSION,
        "classes": classes,
        "confidence_threshold": float(confidence_threshold),
        "min_margin": float(min_margin),
        "ood_nu": float(ood_nu),
        "training_samples_total": int(len(y)),
        "audit": audit,
        "holdout_f1_macro": metrics["f1_macro"],
        "trained_at": trained_at,
        "dataset_dir": str(dataset_dir),
    }
    with open(metadata_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return bundle, metrics


def main():
    parser = argparse.ArgumentParser(
        description="Train experimental Butter adulterant-material recognizer (not for authentication)."
    )
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--report-path", default=str(DEFAULT_REPORT_PATH))
    parser.add_argument("--feature-config-path", default=str(DEFAULT_FEATURE_CONFIG_PATH))
    parser.add_argument("--metadata-path", default=str(DEFAULT_METADATA_PATH))
    args = parser.parse_args()

    _, metrics = train_experimental_adulterant_model(
        dataset_dir=args.dataset_dir,
        model_path=args.model_path,
        report_path=args.report_path,
        feature_config_path=args.feature_config_path,
        metadata_path=args.metadata_path,
    )
    print(EXPERIMENTAL_STATUS_TEXT)
    print(f"Selected experimental classifier: {metrics['selected_model']}")
    print(f"Holdout accuracy: {metrics['accuracy']:.4f}, macro F1: {metrics['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
