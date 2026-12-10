"""
Honey hyperspectral feature schema, validation, and spectral preprocessing.

Canonical specification (University of Auckland HSI Honey Dataset):
  - Sensor: Surface Optics SOC-710 push-broom hyperspectral imager
  - Spectral range: 399.40 nm to 1063.79 nm across 128 ordered bands (~5 nm step)
  - Units: Calibrated reflectance (typically ~0.02 to ~1.16)

Note: This module is strictly for calibrated hyperspectral reflectance vectors.
Ordinary RGB consumer photographs are never accepted as spectral input.
"""
from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

HONEY_FEATURE_VERSION = "honey-hsi-v1"
NUM_SPECTRAL_BANDS = 128
WAVELENGTH_UNIT = "nm"

HONEY_WAVELENGTH_COLUMNS: Tuple[str, ...] = (
    "399.40nm", "404.39nm", "409.38nm", "414.37nm", "419.37nm", "424.38nm",
    "429.38nm", "434.40nm", "439.41nm", "444.43nm", "449.45nm", "454.48nm",
    "459.51nm", "464.54nm", "469.58nm", "474.62nm", "479.67nm", "484.72nm",
    "489.77nm", "494.83nm", "499.89nm", "504.95nm", "510.02nm", "515.10nm",
    "520.17nm", "525.25nm", "530.34nm", "535.43nm", "540.52nm", "545.61nm",
    "550.71nm", "555.82nm", "560.93nm", "566.04nm", "571.15nm", "576.27nm",
    "581.40nm", "586.52nm", "591.65nm", "596.79nm", "601.93nm", "607.07nm",
    "612.22nm", "617.37nm", "622.52nm", "627.68nm", "632.84nm", "638.00nm",
    "643.17nm", "648.35nm", "653.53nm", "658.71nm", "663.89nm", "669.08nm",
    "674.27nm", "679.47nm", "684.67nm", "689.87nm", "695.08nm", "700.29nm",
    "705.51nm", "710.73nm", "715.95nm", "721.18nm", "726.41nm", "731.65nm",
    "736.89nm", "742.13nm", "747.38nm", "752.63nm", "757.88nm", "763.14nm",
    "768.40nm", "773.67nm", "778.94nm", "784.21nm", "789.49nm", "794.77nm",
    "800.06nm", "805.35nm", "810.64nm", "815.94nm", "821.24nm", "826.55nm",
    "831.85nm", "837.17nm", "842.48nm", "847.80nm", "853.13nm", "858.46nm",
    "863.79nm", "869.12nm", "874.46nm", "879.81nm", "885.16nm", "890.51nm",
    "895.86nm", "901.22nm", "906.58nm", "911.95nm", "917.32nm", "922.70nm",
    "928.07nm", "933.46nm", "938.84nm", "944.23nm", "949.63nm", "955.03nm",
    "960.43nm", "965.83nm", "971.24nm", "976.66nm", "982.07nm", "987.49nm",
    "992.92nm", "998.35nm", "1003.78nm", "1009.22nm", "1014.66nm", "1020.10nm",
    "1025.55nm", "1031.00nm", "1036.46nm", "1041.92nm", "1047.38nm", "1052.85nm",
    "1058.32nm", "1063.79nm",
)
HONEY_WAVELENGTH_SET = set(HONEY_WAVELENGTH_COLUMNS)
HONEY_WAVELENGTHS_NM: Tuple[float, ...] = tuple(
    float(col[:-2]) for col in HONEY_WAVELENGTH_COLUMNS
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tif", ".tiff"}
ALLOWED_METADATA_COLS = {
    "Brand", "Acquisition", "Concentration_Class", "Concentration", "Class",
    "acq_block_id", "mixture_id", "product_id", "is_paired_product",
    "is_pure_sugar_reference", "concentration_clean", "binary_label",
    "concentration_anomaly_flag", "Adultration",
}

REFLECTANCE_MIN = -0.1
REFLECTANCE_MAX = 2.5
MIN_SPECTRUM_STD = 1e-4

IMAGE_SIGNATURES = (
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"BM",
    b"RIFF",
)


def _check_not_image_file(path: Path) -> None:
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        raise ValueError(
            "Honey detection requires calibrated 128-band hyperspectral CSV data "
            "(399.40nm-1063.79nm), not an RGB photograph."
        )
    with open(path, "rb") as fh:
        head = fh.read(16)
    for sig in IMAGE_SIGNATURES:
        if head.startswith(sig):
            raise ValueError(
                "Uploaded file is a binary image rather than a hyperspectral CSV table. "
                "Honey screening cannot run on ordinary photographs."
            )
    if b"\x00" in head:
        raise ValueError("Uploaded file appears to be binary rather than a spectral CSV.")


def validate_wavelength_headers(
    headers: Sequence[str],
    allow_known_metadata: bool = False,
) -> Tuple[str, ...]:
    """Validate that spectral headers match the 128 documented bands, units (nm), and order."""
    cols = [str(c).strip() for c in headers]
    if len(cols) == NUM_SPECTRAL_BANDS:
        if tuple(cols) != HONEY_WAVELENGTH_COLUMNS:
            raise ValueError(
                "Spectral columns must exactly match the 128 documented wavelength bands "
                "with 'nm' units in ascending order (399.40nm to 1063.79nm)."
            )
        return HONEY_WAVELENGTH_COLUMNS

    if allow_known_metadata:
        spec_cols = [c for c in cols if c in HONEY_WAVELENGTH_SET]
        unknown_cols = [c for c in cols if c not in HONEY_WAVELENGTH_SET and c not in ALLOWED_METADATA_COLS]
        if unknown_cols:
            raise ValueError(
                f"Unexpected non-spectral column(s): {unknown_cols[:5]}. "
                "Provide either 128 wavelength columns ('399.40nm'..'1063.79nm') or documented dataset metadata."
            )
        if tuple(spec_cols) != HONEY_WAVELENGTH_COLUMNS:
            raise ValueError(
                "Expected all 128 spectral columns ('399.40nm' to '1063.79nm') in the documented order."
            )
        return HONEY_WAVELENGTH_COLUMNS

    raise ValueError(
        f"Expected {NUM_SPECTRAL_BANDS} wavelength columns ('399.40nm'..'1063.79nm'), "
        f"received {len(cols)} column(s)."
    )


def validate_spectral_array(values: Any, units: str = WAVELENGTH_UNIT) -> np.ndarray:
    """Validate shape (n, 128), finite floats, wavelength units, and reflectance bounds."""
    if str(units).strip().lower() != WAVELENGTH_UNIT:
        raise ValueError(
            f"Unsupported spectral unit '{units}'. Expected wavelength unit '{WAVELENGTH_UNIT}' "
            "(399.40nm-1063.79nm)."
        )

    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D spectral array, got shape {arr.shape}.")

    if arr.shape[0] == 0:
        raise ValueError("Spectral input contains zero samples.")
    if arr.shape[1] != NUM_SPECTRAL_BANDS:
        raise ValueError(
            f"Expected {NUM_SPECTRAL_BANDS} spectral measurements (399.40nm-1063.79nm), "
            f"received {arr.shape[1]}."
        )
    if not np.isfinite(arr).all():
        raise ValueError("Spectral measurements contain missing (NaN) or non-finite (Inf) values.")
    if (arr < REFLECTANCE_MIN).any() or (arr > REFLECTANCE_MAX).any():
        raise ValueError(
            f"Spectral reflectance values must lie within [{REFLECTANCE_MIN}, {REFLECTANCE_MAX}]. "
            f"Observed range: [{float(arr.min()):.4f}, {float(arr.max()):.4f}]."
        )
    row_stds = arr.std(axis=1)
    if (row_stds < MIN_SPECTRUM_STD).any():
        raise ValueError(
            "One or more spectra are nearly constant/flat (std < 1e-4) and not valid honey spectra."
        )
    return arr


def coerce_spectral_input(
    payload: Any,
    wavelengths: Sequence[str] | None = None,
    units: str = WAVELENGTH_UNIT,
) -> np.ndarray:
    """Coerce list, 2D array, or dict/list-of-dicts into validated (n, 128) float64 array."""
    if isinstance(payload, Mapping):
        keys = list(payload.keys())
        validate_wavelength_headers(keys, allow_known_metadata=False)
        try:
            row = [float(payload[k]) for k in HONEY_WAVELENGTH_COLUMNS]
        except (TypeError, ValueError) as exc:
            raise ValueError("All spectral wavelength entries must be valid numbers.") from exc
        return validate_spectral_array(row, units=units)

    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)) and len(payload) > 0:
        if isinstance(payload[0], Mapping):
            rows = []
            for item in payload:
                if not isinstance(item, Mapping):
                    raise ValueError("Mixed row types in spectral payload.")
                validate_wavelength_headers(list(item.keys()), allow_known_metadata=False)
                try:
                    rows.append([float(item[k]) for k in HONEY_WAVELENGTH_COLUMNS])
                except (TypeError, ValueError) as exc:
                    raise ValueError("All spectral wavelength entries must be valid numbers.") from exc
            return validate_spectral_array(rows, units=units)

    if wavelengths is not None:
        validate_wavelength_headers(wavelengths, allow_known_metadata=False)

    try:
        arr = np.asarray(payload, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Spectral values must all be numeric.") from exc

    return validate_spectral_array(arr, units=units)


def parse_spectral_csv(
    csv_path: str | Path,
    allow_known_metadata: bool = True,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Read and strictly validate a 128-band hyperspectral honey CSV file."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Spectral CSV file not found: {path}")

    _check_not_image_file(path)

    if path.suffix.lower() != ".csv":
        raise ValueError("Only '.csv' hyperspectral files are supported for Honey analysis.")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Could not parse CSV spectral file: {exc}") from exc

    if df.empty:
        raise ValueError("The uploaded spectral CSV contains zero observation rows.")

    spec_cols = validate_wavelength_headers(df.columns, allow_known_metadata=allow_known_metadata)

    try:
        spec_df = df[list(spec_cols)].apply(pd.to_numeric, errors="raise")
    except Exception as exc:
        raise ValueError(f"Non-numeric spectral values detected in CSV: {exc}") from exc

    arr = validate_spectral_array(spec_df.to_numpy(dtype=np.float64), units=WAVELENGTH_UNIT)
    return arr, df


def transform_spectra(X: np.ndarray, mode: str = "sg1_w11") -> np.ndarray:
    """Apply deterministic spectral preprocessing without external state."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    if mode == "raw":
        return arr
    if mode == "snv":
        stds = arr.std(axis=1, keepdims=True)
        return (arr - arr.mean(axis=1, keepdims=True)) / np.where(stds == 0, 1.0, stds)
    if mode == "sg1_w11":
        return savgol_filter(arr, window_length=11, polyorder=2, deriv=1, axis=1)
    if mode == "snv_sg1_w11":
        z = transform_spectra(arr, mode="snv")
        return savgol_filter(z, window_length=11, polyorder=2, deriv=1, axis=1)
    if mode == "l2_sg1_w11":
        d = transform_spectra(arr, mode="sg1_w11")
        norms = np.linalg.norm(d, axis=1, keepdims=True)
        return d / np.where(norms == 0, 1.0, norms)
    raise ValueError(f"Unknown spectral preprocessing mode: {mode}")


def summarize_spectrum(spectrum: np.ndarray) -> dict:
    """Return lightweight physical summary descriptors for reporting."""
    row = np.asarray(spectrum, dtype=np.float64).ravel()
    wl = np.asarray(HONEY_WAVELENGTHS_NM, dtype=np.float64)
    vis_mask = (wl >= 400.0) & (wl < 700.0)
    nir_mask = wl >= 700.0
    return {
        "vis_mean_400_700nm": round(float(row[vis_mask].mean()), 4),
        "nir_mean_700_1064nm": round(float(row[nir_mask].mean()), 4),
        "reflectance_min": round(float(row.min()), 4),
        "reflectance_max": round(float(row.max()), 4),
        "reflectance_mean": round(float(row.mean()), 4),
        "reflectance_std": round(float(row.std()), 4),
    }
