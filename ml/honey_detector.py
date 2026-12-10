"""
Honey Hyperspectral Adulteration Detector (research screening module).

Reads calibrated 128-band SOC-710 hyperspectral reflectance inputs
(399.40 nm - 1063.79 nm), rejects RGB photographs or malformed spectral inputs,
checks out-of-distribution reconstruction error and probability uncertainty bands,
and returns one of:
  - pure_like_reference
  - adulteration_detected
  - inconclusive

Scientific boundaries:
  - Research-model prediction only; never equivalent to accredited lab certification.
  - Exact concentration (%) estimation is withheld because cross-product
    validation showed insufficient generalization across unseen floral varieties.
  - `inconclusive` predictions never enter health-risk fusion.
"""
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np

from ml.honey_features import (
    HONEY_FEATURE_VERSION,
    HONEY_WAVELENGTH_COLUMNS,
    NUM_SPECTRAL_BANDS,
    coerce_spectral_input,
    parse_spectral_csv,
    summarize_spectrum,
    transform_spectra,
)

MODELS_DIR = Path(__file__).resolve().parent / "models"
HONEY_MODEL_PATH = MODELS_DIR / "honey_adulteration_model.joblib"
HONEY_METADATA_PATH = MODELS_DIR / "honey_model_metadata.json"

RESEARCH_DISCLOSURE = (
    "Research-model screening output based on University of Auckland SOC-710 "
    "hyperspectral sugar-adulteration data (399.40-1063.79 nm); not certified laboratory analysis."
)


class HoneyDetector:
    """Lazy-loading detector for 128-band honey hyperspectral screening."""

    def __init__(
        self,
        model_path: Path | str = HONEY_MODEL_PATH,
        metadata_path: Path | str = HONEY_METADATA_PATH,
    ):
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.bundle: Dict[str, Any] | None = None
        self.metadata: Dict[str, Any] | None = None

    def is_trained(self) -> bool:
        return self.model_path.exists()

    def _load(self) -> Dict[str, Any]:
        if self.bundle is None:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    "Honey hyperspectral model has not been trained yet."
                )
            bundle = joblib.load(self.model_path)
            if bundle.get("feature_version") != HONEY_FEATURE_VERSION:
                raise ValueError(
                    f"Honey model feature version mismatch: expected {HONEY_FEATURE_VERSION}, "
                    f"found {bundle.get('feature_version')}."
                )
            self.bundle = bundle
        if self.metadata is None and self.metadata_path.exists():
            with open(self.metadata_path, "r", encoding="utf-8") as fh:
                self.metadata = json.load(fh)
        return self.bundle

    def get_status(self) -> Dict[str, Any]:
        if not self.is_trained():
            return {
                "trained": False,
                "modality": "hyperspectral_128_bands",
                "wavelength_range": "399.40nm-1063.79nm",
                "expected_bands": NUM_SPECTRAL_BANDS,
                "model_path": str(self.model_path),
                "message": "Honey hyperspectral model artifact not found.",
            }
        bundle = self._load()
        val_summary = (self.metadata or {}).get("validation_summary", {})
        return {
            "trained": True,
            "modality": "hyperspectral_128_bands",
            "wavelength_range": "399.40nm-1063.79nm",
            "expected_bands": NUM_SPECTRAL_BANDS,
            "model_name": (self.metadata or {}).get("model_name", bundle.get("model_type")),
            "model_type": bundle.get("model_type"),
            "feature_version": bundle.get("feature_version"),
            "feature_mode": bundle.get("feature_mode"),
            "trained_at": bundle.get("trained_at"),
            "concentration_supported": bool(bundle.get("concentration_supported", False)),
            "validation_summary": val_summary,
            "disclosure": RESEARCH_DISCLOSURE,
        }

    def _predict_array(self, spectra: np.ndarray) -> List[Dict[str, Any]]:
        bundle = self._load()
        feature_mode = bundle.get("feature_mode", "sg1_w11")
        model = bundle["model"]
        ood_gate = bundle.get("ood_gate")
        lo, hi = tuple(bundle.get("uncertainty_band", [0.40, 0.60]))

        X_feat = transform_spectra(spectra, mode=feature_mode)
        probs = model.predict_proba(X_feat)

        ood_errors = None
        ood_threshold = None
        if ood_gate is not None:
            z = ood_gate["scaler"].transform(X_feat)
            recon = ood_gate["pca"].inverse_transform(ood_gate["pca"].transform(z))
            ood_errors = np.mean((z - recon) ** 2, axis=1)
            ood_threshold = float(ood_gate["threshold"])

        results: List[Dict[str, Any]] = []
        for idx in range(len(spectra)):
            p_pure = float(probs[idx, 0])
            p_adul = float(probs[idx, 1])
            recon_err = float(ood_errors[idx]) if ood_errors is not None else 0.0
            in_dist = True if ood_threshold is None else recon_err <= ood_threshold
            uncertain = lo <= p_adul <= hi

            reasons: List[str] = []
            if not in_dist:
                reasons.append(
                    f"spectral profile falls outside calibrated honey domain (OOD error {recon_err:.4f} > {ood_threshold:.4f})"
                )
            if uncertain:
                reasons.append(
                    f"calibrated adulteration probability ({p_adul:.2f}) lies inside inconclusive zone [{lo:.2f}, {hi:.2f}]"
                )

            summary = summarize_spectrum(spectra[idx])
            if reasons:
                status = "inconclusive"
                label = "Inconclusive"
                is_adulterated = None
                confidence = None
                bypass_health_fusion = True
                message = (
                    "Inconclusive spectral reading: " + "; ".join(reasons) + ". "
                    + RESEARCH_DISCLOSURE
                )
            elif p_adul > hi:
                status = "adulteration_detected"
                label = "Adulteration detected"
                is_adulterated = True
                confidence = p_adul
                bypass_health_fusion = False
                message = (
                    "Hyperspectral derivative signature indicates likely sugar-syrup adulteration "
                    "(research screening only; exact % concentration is withheld because cross-variety "
                    "quantification did not validate reliably). "
                    + RESEARCH_DISCLOSURE
                )
            else:
                status = "pure_like_reference"
                label = "Pure-like reference"
                is_adulterated = False
                confidence = p_pure
                bypass_health_fusion = False
                message = (
                    "Hyperspectral derivative signature aligns with pure reference honey samples in the dataset. "
                    "Does not certify purity against all adulterants or floral sources. "
                    + RESEARCH_DISCLOSURE
                )

            results.append({
                "success": True,
                "model_trained": True,
                "food": "Honey",
                "modality": "hyperspectral_128_bands",
                "status": status,
                "prediction": label,
                "is_adulterated": is_adulterated,
                "confidence": confidence,
                "probabilities": {
                    "pure_like_reference": round(p_pure, 4),
                    "adulteration_detected": round(p_adul, 4),
                },
                "concentration_estimate": None,
                "concentration_supported": False,
                "concentration_note": (
                    "Exact % sugar concentration is intentionally omitted; cross-product LOPO evaluation "
                    "showed 5-class accuracy ~40% on unseen botanical origins."
                ),
                "adulterant_detected": "sugar_syrup" if is_adulterated else None,
                "bypass_health_fusion": bypass_health_fusion,
                "ood_check": {
                    "in_distribution": in_dist,
                    "reconstruction_error": round(recon_err, 6),
                    "threshold": round(ood_threshold, 6) if ood_threshold is not None else None,
                },
                "rejection_reasons": reasons,
                "spectral_summary": summary,
                "model_used": (self.metadata or {}).get("model_name", bundle.get("model_type")),
                "feature_version": bundle.get("feature_version", HONEY_FEATURE_VERSION),
                "disclosure": RESEARCH_DISCLOSURE,
                "message": message,
            })

        return results

    def predict_csv(self, csv_path: str | Path) -> Dict[str, Any]:
        """Validate a 128-band CSV upload and classify each spectral row + batch summary."""
        try:
            spectra, raw_df = parse_spectral_csv(csv_path, allow_known_metadata=True)
            row_predictions = self._predict_array(spectra)
        except (ValueError, FileNotFoundError) as err:
            return {"success": False, "error": str(err)}
        except Exception as err:
            return {"success": False, "error": f"Honey spectral analysis failed: {err}"}

        if len(row_predictions) == 1:
            single = dict(row_predictions[0])
            single["row_count"] = 1
            single["row_predictions"] = row_predictions
            return single

        # Aggregate batch summary across multiple uploaded spectra
        statuses = [r["status"] for r in row_predictions]
        counts = {
            "pure_like_reference": statuses.count("pure_like_reference"),
            "adulteration_detected": statuses.count("adulteration_detected"),
            "inconclusive": statuses.count("inconclusive"),
        }
        in_dist_indices = [i for i, r in enumerate(row_predictions) if r["status"] != "inconclusive"]
        if not in_dist_indices:
            agg_status = "inconclusive"
            agg_label = "Inconclusive"
            is_adul = None
            conf = None
            bypass = True
            msg = (
                f"All {len(row_predictions)} spectral rows were inconclusive (outside calibrated honey domain or uncertain). "
                + RESEARCH_DISCLOSURE
            )
        else:
            mean_p_adul = float(np.mean([row_predictions[i]["probabilities"]["adulteration_detected"] for i in in_dist_indices]))
            mean_p_pure = 1.0 - mean_p_adul
            if counts["adulteration_detected"] > counts["pure_like_reference"] or mean_p_adul >= 0.60:
                agg_status = "adulteration_detected"
                agg_label = "Adulteration detected"
                is_adul = True
                conf = mean_p_adul
                bypass = False
            elif counts["pure_like_reference"] > counts["adulteration_detected"] and mean_p_adul <= 0.40:
                agg_status = "pure_like_reference"
                agg_label = "Pure-like reference"
                is_adul = False
                conf = mean_p_pure
                bypass = False
            else:
                agg_status = "inconclusive"
                agg_label = "Inconclusive"
                is_adul = None
                conf = None
                bypass = True

            msg = (
                f"Batch spectral summary across {len(row_predictions)} rows: "
                f"{counts['adulteration_detected']} adulteration detected, "
                f"{counts['pure_like_reference']} pure-like reference, "
                f"{counts['inconclusive']} inconclusive. "
                + RESEARCH_DISCLOSURE
            )

        mean_spectrum_summary = summarize_spectrum(spectra.mean(axis=0))
        first_meta = {}
        for col in ("Brand", "Class", "Acquisition"):
            if col in raw_df.columns:
                first_meta[col] = str(raw_df[col].iloc[0])

        return {
            "success": True,
            "model_trained": True,
            "food": "Honey",
            "modality": "hyperspectral_128_bands",
            "row_count": len(row_predictions),
            "status_counts": counts,
            "status": agg_status,
            "prediction": agg_label,
            "is_adulterated": is_adul,
            "confidence": conf,
            "probabilities": row_predictions[0]["probabilities"] if len(row_predictions) == 1 else {
                "pure_like_reference": round(float(np.mean([r["probabilities"]["pure_like_reference"] for r in row_predictions])), 4),
                "adulteration_detected": round(float(np.mean([r["probabilities"]["adulteration_detected"] for r in row_predictions])), 4),
            },
            "concentration_estimate": None,
            "concentration_supported": False,
            "concentration_note": row_predictions[0]["concentration_note"],
            "adulterant_detected": "sugar_syrup" if is_adul else None,
            "bypass_health_fusion": bypass,
            "ood_check": {
                "in_distribution_rows": len(in_dist_indices),
                "total_rows": len(row_predictions),
                "in_distribution": len(in_dist_indices) > 0,
            },
            "spectral_summary": mean_spectrum_summary,
            "sample_metadata": first_meta,
            "row_predictions": row_predictions[:50],
            "model_used": row_predictions[0]["model_used"],
            "feature_version": row_predictions[0]["feature_version"],
            "disclosure": RESEARCH_DISCLOSURE,
            "message": msg,
        }

    def predict_spectra(
        self,
        spectra_payload: Any,
        wavelengths: List[str] | None = None,
        units: str = "nm",
    ) -> Dict[str, Any]:
        """Validate and classify spectral vector(s) supplied as list, 2D matrix, or wavelength dict."""
        try:
            spectra = coerce_spectral_input(spectra_payload, wavelengths=wavelengths, units=units)
            preds = self._predict_array(spectra)
        except (ValueError, FileNotFoundError) as err:
            return {"success": False, "error": str(err)}
        except Exception as err:
            return {"success": False, "error": f"Honey spectral prediction failed: {err}"}

        if len(preds) == 1:
            single = dict(preds[0])
            single["row_count"] = 1
            return single
        return {
            "success": True,
            "model_trained": True,
            "food": "Honey",
            "modality": "hyperspectral_128_bands",
            "row_count": len(preds),
            "predictions": preds,
            "disclosure": RESEARCH_DISCLOSURE,
        }

    def predict(self, input_path_or_data: Any) -> Dict[str, Any]:
        """Unified entrypoint: CSV files go through strict CSV validation; photos are rejected."""
        if isinstance(input_path_or_data, (str, Path)):
            return self.predict_csv(input_path_or_data)
        return self.predict_spectra(input_path_or_data)


honey_detector = HoneyDetector()
