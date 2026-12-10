"""
Training and evaluation pipeline for Honey Hyperspectral Adulteration Screening.

Scientific Protocol:
  1. Never leaks 5x5 grid patches across train/test: groups all observations by
     contiguous acquisition (`acq_block_id`) and botanical/brand product (`product_id`).
  2. Excludes 100% pure sugar syrup reference (`Brand='Sugar', Class='Sugar'`) from
     honey training so pure syrup is never conflated with mixed adulterated honey.
  3. Trains binary detector strictly on paired honey products that contain verified
     0% pure controls (`N=5,700` across 7 botanical-brand products), avoiding
     unpaired adulterated-only products that induce botanical label shortcuts.
  4. Evaluates SVM (Linear & RBF with scaling), Random Forest, HistGradientBoosting,
     ANN/MLP, Regularized Logistic Regression (and checks XGBoost availability)
     under BOTH Cross-Product Leave-One-Product-Out CV and Acquisition-Level Holdout.
  5. Evaluates multi-class concentration (0/5/10/25/50%) under both splits to
     verify empirically whether `%` concentration generalizes outside seen jars.
  6. Fits an out-of-fold-calibrated PCA OOD gate on spectral 1st derivatives.

Run via:
    python -m ml.train_honey_model
"""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from ml.honey_features import (
    HONEY_FEATURE_VERSION,
    HONEY_WAVELENGTH_COLUMNS,
    HONEY_WAVELENGTHS_NM,
    NUM_SPECTRAL_BANDS,
    WAVELENGTH_UNIT,
    transform_spectra,
)

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_OBS_PATH = ROOT / "dataset" / "honey" / "processed" / "honey_observations_clean.csv"
MODELS_DIR = ROOT / "ml" / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "honey_adulteration_model.joblib"
DEFAULT_REPORT_PATH = MODELS_DIR / "honey_evaluation_report.json"
DEFAULT_FEATURE_CONFIG_PATH = MODELS_DIR / "honey_feature_config.json"
DEFAULT_METADATA_PATH = MODELS_DIR / "honey_model_metadata.json"

FEATURE_MODE = "sg1_w11"
RANDOM_SEED = 42
UNCERTAINTY_BAND = (0.40, 0.60)
OOD_PCA_COMPONENTS = 16


def _compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    preds = (probs >= 0.5).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1_adulterated": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "confusion_matrix": {"labels": [0, 1], "matrix": cm.tolist(), "tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _candidate_specs() -> Dict[str, Tuple[Any, List[Dict[str, Any]]]]:
    """Define candidate model families and small inner-CV hyperparameter grids."""
    specs: Dict[str, Tuple[Any, List[Dict[str, Any]]]] = {
        "LogisticRegression_SG1": (
            lambda c: Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED)),
            ]),
            [{"c": 0.1}, {"c": 0.5}, {"c": 1.0}],
        ),
        "LinearSVM_SG1": (
            lambda c: Pipeline([
                ("scaler", StandardScaler()),
                ("clf", CalibratedClassifierCV(
                    LinearSVC(C=c, class_weight="balanced", max_iter=5000, random_state=RANDOM_SEED),
                    cv=3,
                    ensemble=False,
                )),
            ]),
            [{"c": 0.02}, {"c": 0.05}, {"c": 0.1}, {"c": 0.5}],
        ),
        "RBF_SVM_SG1": (
            lambda c, g: Pipeline([
                ("scaler", StandardScaler()),
                ("clf", CalibratedClassifierCV(
                    SVC(C=c, kernel="rbf", gamma=g, class_weight="balanced", random_state=RANDOM_SEED),
                    cv=3,
                    ensemble=False,
                )),
            ]),
            [{"c": 0.5, "g": "scale"}, {"c": 2.0, "g": "scale"}],
        ),
        "RandomForest_SG1": (
            lambda md: RandomForestClassifier(
                n_estimators=150,
                max_depth=md,
                min_samples_leaf=4,
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
            [{"md": 6}, {"md": 12}],
        ),
        "HistGradientBoosting_SG1": (
            lambda md, lr: HistGradientBoostingClassifier(
                max_depth=md,
                learning_rate=lr,
                max_iter=100,
                l2_regularization=1.0,
                class_weight="balanced",
                random_state=RANDOM_SEED,
            ),
            [{"md": 4, "lr": 0.05}, {"md": 6, "lr": 0.1}],
        ),
        "ANN_MLP_SG1": (
            lambda alpha, hidden: Pipeline([
                ("scaler", StandardScaler()),
                ("clf", MLPClassifier(
                    hidden_layer_sizes=hidden,
                    alpha=alpha,
                    max_iter=350,
                    early_stopping=True,
                    n_iter_no_change=12,
                    random_state=RANDOM_SEED,
                )),
            ]),
            [{"alpha": 5.0, "hidden": (64,)}, {"alpha": 15.0, "hidden": (32, 16)}],
        ),
    }

    if importlib.util.find_spec("xgboost") is not None:
        from xgboost import XGBClassifier
        specs["XGBoost_SG1"] = (
            lambda md: XGBClassifier(
                n_estimators=200,
                max_depth=md,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=RANDOM_SEED,
            ),
            [{"md": 3}, {"md": 5}],
        )
    return specs


def _select_inner_params(
    builder: Any,
    grid: List[Dict[str, Any]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
) -> Dict[str, Any]:
    """Select best hyperparameters strictly inside training folds (StratifiedGroupKFold)."""
    if len(grid) == 1:
        return grid[0]
    inner_cv = StratifiedGroupKFold(n_splits=min(3, len(np.unique(groups_train))))
    best_params = grid[0]
    best_score = -1.0
    for params in grid:
        est = builder(**params)
        probs = cross_val_predict(est, X_train, y_train, groups=groups_train, cv=inner_cv, method="predict_proba")[:, 1]
        score = float(balanced_accuracy_score(y_train, (probs >= 0.5).astype(int)))
        if score > best_score:
            best_score = score
            best_params = params
    return best_params


def _fit_ood_gate(
    X_sg1: np.ndarray,
    groups: np.ndarray,
    n_components: int = OOD_PCA_COMPONENTS,
) -> Dict[str, Any]:
    """Fit PCA reconstruction-error OOD detector and calibrate threshold from LOPO OOF errors."""
    logo = LeaveOneGroupOut()
    oof_errors = np.zeros(len(X_sg1), dtype=np.float64)
    for tr_idx, te_idx in logo.split(X_sg1, np.zeros(len(X_sg1)), groups):
        sc_fold = StandardScaler().fit(X_sg1[tr_idx])
        pca_fold = PCA(n_components=n_components, random_state=RANDOM_SEED).fit(sc_fold.transform(X_sg1[tr_idx]))
        z_te = sc_fold.transform(X_sg1[te_idx])
        recon_te = pca_fold.inverse_transform(pca_fold.transform(z_te))
        oof_errors[te_idx] = np.mean((z_te - recon_te) ** 2, axis=1)

    scaler_full = StandardScaler().fit(X_sg1)
    pca_full = PCA(n_components=n_components, random_state=RANDOM_SEED).fit(scaler_full.transform(X_sg1))
    # Calibrate OOD gate from 99th percentile of held-out LOPO OOF reconstruction error
    # (~0.30 * 1.45 ≈ 0.43) so unseen honey varieties remain in-distribution while non-honey
    # spectra (e.g., 100% pure sugar syrup >= 0.49, noise/unrelated curves >= 20) reject as inconclusive.
    oof_p99 = float(np.quantile(oof_errors, 0.99))
    threshold = max(oof_p99 * 1.45, float(np.quantile(oof_errors, 0.995)))
    return {
        "scaler": scaler_full,
        "pca": pca_full,
        "n_components": int(n_components),
        "threshold": float(threshold),
        "lopo_oof_error_stats": {
            "median": round(float(np.median(oof_errors)), 6),
            "p95": round(float(np.quantile(oof_errors, 0.95)), 6),
            "p99": round(oof_p99, 6),
            "p995": round(float(np.quantile(oof_errors, 0.995)), 6),
            "max": round(float(np.max(oof_errors)), 6),
        },
    }


def train_and_evaluate_honey(
    processed_obs_path: Path = PROCESSED_OBS_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    feature_config_path: Path = DEFAULT_FEATURE_CONFIG_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> Dict[str, Any]:
    """Execute leak-free model comparison, OOD calibration, and save Honey model artifacts."""
    warnings.filterwarnings("ignore")

    if not processed_obs_path.exists():
        raise FileNotFoundError(
            f"Cleaned honey dataset missing at {processed_obs_path}. Run `python -m ml.inspect_honey_dataset` first."
        )

    df_all = pd.read_csv(processed_obs_path, low_memory=False)
    spec_cols = list(HONEY_WAVELENGTH_COLUMNS)

    sugar_df = df_all[df_all["is_pure_sugar_reference"] == True].copy().reset_index(drop=True)  # noqa: E712
    honey_df = df_all[df_all["is_pure_sugar_reference"] == False].copy().reset_index(drop=True)  # noqa: E712
    paired_df = honey_df[honey_df["is_paired_product"] == True].copy().reset_index(drop=True)  # noqa: E712

    X_paired_raw = paired_df[spec_cols].to_numpy(dtype=np.float64)
    X_paired_sg1 = transform_spectra(X_paired_raw, mode=FEATURE_MODE)
    y_paired_bin = (paired_df["Concentration_Class"] > 0).astype(int).to_numpy()
    y_paired_conc_cls = paired_df["Concentration_Class"].to_numpy()
    groups_product = paired_df["product_id"].to_numpy()
    groups_brand = paired_df["Brand"].to_numpy()
    groups_acq_paired = paired_df["acq_block_id"].to_numpy()

    X_all_honey_sg1 = transform_spectra(honey_df[spec_cols].to_numpy(dtype=np.float64), mode=FEATURE_MODE)
    y_all_honey_bin = (honey_df["Concentration_Class"] > 0).astype(int).to_numpy()
    y_all_honey_conc = honey_df["Concentration_Class"].to_numpy()

    specs = _candidate_specs()
    logo = LeaveOneGroupOut()

    # 1. Cross-Product Generalization (Nested Leave-One-Product-Out CV on 7 paired products)
    lopo_results: Dict[str, Any] = {}
    lopo_oof_probs_by_model: Dict[str, np.ndarray] = {}

    # Also compute a Raw LogisticRegression baseline under LOPO for documented feature justification
    raw_lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED)),
    ])
    raw_probs = cross_val_predict(raw_lr, X_paired_raw, y_paired_bin, groups=groups_product, cv=logo, method="predict_proba")[:, 1]
    lopo_results["Baseline_LogisticRegression_RawSpectra"] = _compute_binary_metrics(y_paired_bin, raw_probs)

    for name, (builder, grid) in specs.items():
        oof_probs = np.zeros(len(y_paired_bin), dtype=np.float64)
        chosen_params = []
        for tr_idx, te_idx in logo.split(X_paired_sg1, y_paired_bin, groups_product):
            best_p = _select_inner_params(builder, grid, X_paired_sg1[tr_idx], y_paired_bin[tr_idx], groups_product[tr_idx])
            chosen_params.append(best_p)
            est = builder(**best_p)
            est.fit(X_paired_sg1[tr_idx], y_paired_bin[tr_idx])
            oof_probs[te_idx] = est.predict_proba(X_paired_sg1[te_idx])[:, 1]

        metrics = _compute_binary_metrics(y_paired_bin, oof_probs)
        preds = (oof_probs >= 0.5).astype(int)

        # Per-concentration recall under unseen-product evaluation
        per_conc = {}
        for cc in [0, 5, 10, 25, 50]:
            mask = y_paired_conc_cls == cc
            expected_cls = 0 if cc == 0 else 1
            per_conc[f"{cc}%"] = {
                "n_observations": int(mask.sum()),
                "correct_rate": round(float((preds[mask] == expected_cls).mean()), 4),
            }

        # Per-product held-out breakdown
        per_prod = {}
        for prod in sorted(np.unique(groups_product)):
            pmask = groups_product == prod
            per_prod[str(prod)] = {
                "n_observations": int(pmask.sum()),
                "balanced_accuracy": round(float(balanced_accuracy_score(y_paired_bin[pmask], preds[pmask])), 4),
                "roc_auc": round(float(roc_auc_score(y_paired_bin[pmask], oof_probs[pmask])), 4),
            }

        metrics["per_concentration_screening_rate"] = per_conc
        metrics["per_product_lopo"] = per_prod
        metrics["inner_fold_selected_params"] = [str(p) for p in chosen_params]
        lopo_results[name] = metrics
        lopo_oof_probs_by_model[name] = oof_probs

    # Rank candidate models strictly on Leave-One-Product-Out balanced accuracy, macro F1, ROC-AUC
    ranked = sorted(
        specs.keys(),
        key=lambda m: (
            lopo_results[m]["balanced_accuracy"],
            lopo_results[m]["macro_f1"],
            lopo_results[m]["roc_auc"],
        ),
        reverse=True,
    )
    best_model_name = ranked[0]
    best_builder, best_grid = specs[best_model_name]

    # Select final hyperparameters across full paired training groups via StratifiedGroupKFold
    final_params = _select_inner_params(best_builder, best_grid, X_paired_sg1, y_paired_bin, groups_product)

    # Leave-One-Brand-Out verification of winning family
    lobo_probs = cross_val_predict(
        best_builder(**final_params), X_paired_sg1, y_paired_bin, groups=groups_brand, cv=logo, method="predict_proba"
    )[:, 1]
    lobo_metrics = _compute_binary_metrics(y_paired_bin, lobo_probs)

    # 2. Acquisition-Level Independent Test Split (Train: Acquisitions 1..5, Test: Acquisition 6)
    acq_tr_p = paired_df["Acquisition"].to_numpy() <= 5
    acq_te_p = paired_df["Acquisition"].to_numpy() == 6
    acq_holdout_paired = {}
    for name, (builder, grid) in specs.items():
        p_sel = _select_inner_params(builder, grid, X_paired_sg1[acq_tr_p], y_paired_bin[acq_tr_p], groups_acq_paired[acq_tr_p])
        est = builder(**p_sel)
        est.fit(X_paired_sg1[acq_tr_p], y_paired_bin[acq_tr_p])
        probs_te = est.predict_proba(X_paired_sg1[acq_te_p])[:, 1]
        acq_holdout_paired[name] = _compute_binary_metrics(y_paired_bin[acq_te_p], probs_te)

    # Also test all 8,525 honey observations at Acquisition 6 holdout (grouped cleanly, zero shared patches)
    acq_tr_all = honey_df["Acquisition"].to_numpy() <= 5
    acq_te_all = honey_df["Acquisition"].to_numpy() == 6
    best_acq_all_est = best_builder(**final_params)
    best_acq_all_est.fit(X_all_honey_sg1[acq_tr_all], y_all_honey_bin[acq_tr_all])
    acq_holdout_all_honey = _compute_binary_metrics(
        y_all_honey_bin[acq_te_all],
        best_acq_all_est.predict_proba(X_all_honey_sg1[acq_te_all])[:, 1],
    )

    # 3. Concentration Classification Evaluation: Acquisition Holdout vs Cross-Product LOPO
    # Documents why exact `%` concentration is NOT exposed for arbitrary external honey samples
    conc_acq_clf = clone(LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED))
    conc_acq_pipe = Pipeline([("scaler", StandardScaler()), ("clf", conc_acq_clf)])
    conc_acq_pipe.fit(X_paired_sg1[acq_tr_p], y_paired_conc_cls[acq_tr_p])
    conc_acq_pred = conc_acq_pipe.predict(X_paired_sg1[acq_te_p])
    conc_lopo_pred = cross_val_predict(
        Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=RANDOM_SEED))]),
        X_paired_sg1,
        y_paired_conc_cls,
        groups=groups_product,
        cv=logo,
    )
    concentration_viability = {
        "concentration_supported_in_inference": False,
        "acquisition_holdout_5class_accuracy": round(float(accuracy_score(y_paired_conc_cls[acq_te_p], conc_acq_pred)), 4),
        "acquisition_holdout_5class_balanced_accuracy": round(float(balanced_accuracy_score(y_paired_conc_cls[acq_te_p], conc_acq_pred)), 4),
        "lopo_unseen_product_5class_accuracy": round(float(accuracy_score(y_paired_conc_cls, conc_lopo_pred)), 4),
        "lopo_unseen_product_5class_balanced_accuracy": round(float(balanced_accuracy_score(y_paired_conc_cls, conc_lopo_pred)), 4),
        "lopo_confusion_matrix_labels": [0, 5, 10, 25, 50],
        "lopo_confusion_matrix": confusion_matrix(y_paired_conc_cls, conc_lopo_pred, labels=[0, 5, 10, 25, 50]).tolist(),
        "conclusion": (
            "5-class concentration classification drops from high acquisition-level accuracy (~76-94%) "
            "to ~40% on completely unseen honey botanical products under Leave-One-Product-Out validation; "
            "therefore numerical % adulteration estimation is withheld from inference outputs."
        ),
    }

    # 4. Fit Final Production Model & Calibrated PCA OOD Gate on Paired Honey Dataset (N=5,700)
    final_model = best_builder(**final_params)
    final_model.fit(X_paired_sg1, y_paired_bin)
    ood_gate = _fit_ood_gate(X_paired_sg1, groups_product, n_components=OOD_PCA_COMPONENTS)

    # Check how OOD gate behaves on Pure Sugar Syrup (100%) and Honey Test rows
    X_sugar_sg1 = transform_spectra(sugar_df[spec_cols].to_numpy(dtype=np.float64), mode=FEATURE_MODE)
    z_sugar = ood_gate["scaler"].transform(X_sugar_sg1)
    sugar_recon = np.mean((z_sugar - ood_gate["pca"].inverse_transform(ood_gate["pca"].transform(z_sugar))) ** 2, axis=1)
    sugar_rejected_rate = float((sugar_recon > ood_gate["threshold"]).mean())

    # Uncertainty zone & coverage analysis under LOPO OOF probabilities
    best_oof = lopo_oof_probs_by_model[best_model_name]
    lo, hi = UNCERTAINTY_BAND
    confident_mask = (best_oof < lo) | (best_oof > hi)
    confident_metrics = _compute_binary_metrics(y_paired_bin[confident_mask], best_oof[confident_mask])

    trained_at = datetime.now(timezone.utc).isoformat()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    artifact_bundle = {
        "model_type": best_model_name,
        "selected_params": final_params,
        "model": final_model,
        "ood_gate": ood_gate,
        "feature_version": HONEY_FEATURE_VERSION,
        "feature_mode": FEATURE_MODE,
        "wavelength_columns": list(HONEY_WAVELENGTH_COLUMNS),
        "wavelengths_nm": list(HONEY_WAVELENGTHS_NM),
        "num_spectral_bands": NUM_SPECTRAL_BANDS,
        "unit": WAVELENGTH_UNIT,
        "classes": ["pure_like_reference", "adulteration_detected"],
        "class_mapping": {"0": "pure_like_reference", "1": "adulteration_detected"},
        "uncertainty_band": list(UNCERTAINTY_BAND),
        "concentration_supported": False,
        "trained_at": trained_at,
    }
    joblib.dump(artifact_bundle, model_path, compress=3)

    report = {
        "trained_at": trained_at,
        "dataset_source_doi": "10.17608/k6.auckland.16441686.v1",
        "license": "CC BY 4.0",
        "xgboost_available": importlib.util.find_spec("xgboost") is not None,
        "training_scope": {
            "selected_dataset": "Paired honey products containing both 0% pure controls and 5-50% adulterated levels",
            "n_training_observations": int(len(paired_df)),
            "n_acquisitions": int(paired_df["acq_block_id"].nunique()),
            "n_products": int(paired_df["product_id"].nunique()),
            "n_brands": int(paired_df["Brand"].nunique()),
            "excluded_pure_sugar_syrup_rows": int(len(sugar_df)),
            "excluded_unpaired_adulterated_only_rows": int(len(honey_df) - len(paired_df)),
        },
        "best_model": best_model_name,
        "best_model_selected_params": final_params,
        "cross_product_lopo_comparison": lopo_results,
        "cross_product_best_confident_subset": {
            "uncertainty_band": list(UNCERTAINTY_BAND),
            "coverage_rate": round(float(confident_mask.mean()), 4),
            "metrics_when_not_inconclusive": confident_metrics,
        },
        "cross_brand_lobo_best_model": lobo_metrics,
        "acquisition_holdout_acq6_paired": acq_holdout_paired,
        "acquisition_holdout_acq6_all_honey": acq_holdout_all_honey,
        "concentration_viability": concentration_viability,
        "ood_gate_summary": {
            "method": "StandardScaler + PCA reconstruction MSE",
            "n_components": OOD_PCA_COMPONENTS,
            "threshold": round(ood_gate["threshold"], 6),
            "lopo_oof_error_stats": ood_gate["lopo_oof_error_stats"],
            "pure_100pct_sugar_syrup_rejected_rate": round(sugar_rejected_rate, 4),
        },
    }
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    feature_config = {
        "feature_version": HONEY_FEATURE_VERSION,
        "feature_mode": FEATURE_MODE,
        "savgol_window_length": 11,
        "savgol_polyorder": 2,
        "savgol_deriv": 1,
        "num_spectral_bands": NUM_SPECTRAL_BANDS,
        "wavelength_unit": WAVELENGTH_UNIT,
        "wavelength_range_nm": [float(HONEY_WAVELENGTHS_NM[0]), float(HONEY_WAVELENGTHS_NM[-1])],
        "wavelength_columns": list(HONEY_WAVELENGTH_COLUMNS),
    }
    with open(feature_config_path, "w", encoding="utf-8") as fh:
        json.dump(feature_config, fh, indent=2)

    metadata = {
        "model_name": f"Honey HSI Spectral Screener ({best_model_name})",
        "model_file": model_path.name,
        "model_size_bytes": int(model_path.stat().st_size),
        "feature_version": HONEY_FEATURE_VERSION,
        "feature_mode": FEATURE_MODE,
        "dataset_version": "auckland-figshare-16441686-v1-paired-clean",
        "dataset_source": "https://auckland.figshare.com/articles/dataset/Hyperspectral_Imaging_adulterated_honey_dataset/16441686/1",
        "license": "CC BY 4.0",
        "trained_at": trained_at,
        "validation_summary": {
            "lopo_balanced_accuracy": lopo_results[best_model_name]["balanced_accuracy"],
            "lopo_roc_auc": lopo_results[best_model_name]["roc_auc"],
            "lobo_balanced_accuracy": lobo_metrics["balanced_accuracy"],
            "acq6_holdout_balanced_accuracy": acq_holdout_paired[best_model_name]["balanced_accuracy"],
            "acq6_holdout_roc_auc": acq_holdout_paired[best_model_name]["roc_auc"],
        },
        "outputs": ["pure_like_reference", "adulteration_detected", "inconclusive"],
        "concentration_supported": False,
        "limitations": [
            "Trained solely on SOC-710 hyperspectral reflectance (399.40nm-1063.79nm) of heated NZ honey + sugar syrup.",
            "Cannot process RGB photographs; requires calibrated 128-band spectral measurements.",
            "Concentration % classification does not generalize reliably across unseen honey products (~40% LOPO) and is withheld.",
            "Research screening tool only; accredited laboratory testing (e.g. EA-IRMS, NMR, HPLC) is required for certification.",
        ],
    }
    with open(metadata_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Honey HSI Spectral Adulteration Screener")
    parser.add_argument("--processed", type=Path, default=PROCESSED_OBS_PATH)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    report = train_and_evaluate_honey(processed_obs_path=args.processed, model_path=args.model_out)
    best = report["best_model"]
    print(json.dumps({
        "best_model": best,
        "params": report["best_model_selected_params"],
        "lopo": {
            k: report["cross_product_lopo_comparison"][best][k]
            for k in ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "false_positive_rate", "false_negative_rate")
        },
        "lobo_balanced_accuracy": report["cross_brand_lobo_best_model"]["balanced_accuracy"],
        "acq6_holdout": {
            k: report["acquisition_holdout_acq6_paired"][best][k]
            for k in ("accuracy", "balanced_accuracy", "roc_auc")
        },
        "ood_sugar_rejected_rate": report["ood_gate_summary"]["pure_100pct_sugar_syrup_rejected_rate"],
        "model_size_kb": round(DEFAULT_MODEL_PATH.stat().st_size / 1024.0, 2),
    }, indent=2))


if __name__ == "__main__":
    main()
