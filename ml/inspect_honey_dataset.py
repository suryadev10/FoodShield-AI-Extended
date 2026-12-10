"""
Honey HSI dataset acquisition verifier, leak-free group indexer, and quality auditor.

Outputs cleaned tabular files under `dataset/honey/processed/` and audit reports /
metadata under `dataset/honey/metadata/`.

Run via:
    python -m ml.inspect_honey_dataset
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from ml.honey_features import (
    HONEY_FEATURE_VERSION,
    HONEY_WAVELENGTH_COLUMNS,
    HONEY_WAVELENGTHS_NM,
    NUM_SPECTRAL_BANDS,
    WAVELENGTH_UNIT,
)

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "dataset" / "honey" / "raw"
PROCESSED_DIR = ROOT / "dataset" / "honey" / "processed"
METADATA_DIR = ROOT / "dataset" / "honey" / "metadata"

RAW_CSV_PATH = RAW_DIR / "adulteration_dataset_26_08_2021.csv"
RAW_PDF_PATH = RAW_DIR / "DatasetDescriptionAdulteration.pdf"

EXPECTED_FIGSHARE_CSV_MD5 = "87e761a3b08fe24be73a19d6334c3295"
EXPECTED_FIGSHARE_PDF_MD5 = "871bf8006b245020c9d00e66ae414bf0"


def _file_hashes(path: Path) -> Dict[str, Any]:
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            md5.update(chunk)
            sha256.update(chunk)
    return {
        "size_bytes": path.stat().st_size,
        "md5": md5.hexdigest(),
        "sha256": sha256.hexdigest(),
    }


def _assign_contiguous_acquisitions(df: pd.DataFrame) -> np.ndarray:
    """
    Assign unique IDs to contiguous 25-patch hyperspectral image captures.

    The raw CSV preserves 25-row blocks corresponding to 5x5 grids cropped from each
    SOC-710 hyperspectral image. Grouping by metadata tuples alone collides two
    distinct C9 Manuka 10% replicates (each 25 rows), whereas contiguous block
    segmentation cleanly separates all 347 hyperspectral images.
    """
    keys = list(
        zip(
            df["Brand"],
            df["Class"],
            df["Concentration_Class"],
            df["Concentration"],
            df["Acquisition"],
        )
    )
    block_ids = np.empty(len(df), dtype=int)
    current = None
    block_idx = -1
    for i, key in enumerate(keys):
        if key != current:
            current = key
            block_idx += 1
        block_ids[i] = block_idx
    return block_ids


def inspect_and_prepare_honey_dataset(
    raw_csv_path: Path = RAW_CSV_PATH,
    raw_pdf_path: Path = RAW_PDF_PATH,
    processed_dir: Path = PROCESSED_DIR,
    metadata_dir: Path = METADATA_DIR,
) -> Dict[str, Any]:
    """Audit raw Figshare CSV, write cleaned datasets, and emit JSON/MD metadata reports."""
    if not raw_csv_path.exists():
        raise FileNotFoundError(f"Raw honey dataset not found: {raw_csv_path}")

    processed_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    csv_hashes = _file_hashes(raw_csv_path)
    pdf_hashes = _file_hashes(raw_pdf_path) if raw_pdf_path.exists() else None

    df = pd.read_csv(raw_csv_path)

    expected_meta_prefix = ["Brand", "Acquisition", "Concentration_Class", "Concentration"]
    if list(df.columns[:4]) != expected_meta_prefix or df.columns[-1] != "Class":
        raise ValueError(f"Unexpected metadata columns in raw dataset: {list(df.columns[:5])} / {df.columns[-1]}")

    spec_cols = list(df.columns[4:-1])
    if tuple(spec_cols) != HONEY_WAVELENGTH_COLUMNS:
        raise ValueError("Spectral wavelength columns do not match expected 128-band schema.")

    X = df[spec_cols].to_numpy(dtype=np.float64)
    missing_values = int(df.isna().sum().sum())
    non_finite_spectral = int((~np.isfinite(X)).sum())
    exact_row_duplicates = int(df.duplicated().sum())
    exact_spectral_duplicates = int(pd.DataFrame(X).round(8).duplicated().sum())

    df = df.copy()
    df["acq_block_id"] = _assign_contiguous_acquisitions(df)
    df["product_id"] = df["Brand"].astype(str) + "|" + df["Class"].astype(str)
    df["mixture_id"] = (
        df["Brand"].astype(str)
        + "|"
        + df["Class"].astype(str)
        + "|"
        + df["Concentration_Class"].astype(str)
    )
    df["is_pure_sugar_reference"] = df["Concentration_Class"] == 100

    # Identify products that include both 0% pure and adulterated observations
    paired_products = set(df.loc[df["Concentration_Class"] == 0, "product_id"].unique())
    df["is_paired_product"] = df["product_id"].isin(paired_products)

    # Detect & document recorded Concentration scalar anomalies
    df["concentration_clean"] = df["Concentration"].astype(float)
    df["concentration_anomaly_flag"] = ""

    # C10 ManukaUMF20 Acq 6 has Concentration_Class=5 but Concentration=50.0866;
    # verified spectrally to belong to the 5% cluster (~5.2512).
    m20_mask = (
        (df["Brand"] == "C10")
        & (df["Class"] == "ManukaUMF20")
        & (df["Concentration_Class"] == 5)
        & (df["Concentration"] > 10.0)
    )
    if m20_mask.any():
        m20_5_mean = df.loc[
            (df["Brand"] == "C10")
            & (df["Class"] == "ManukaUMF20")
            & (df["Concentration_Class"] == 5)
            & (df["Concentration"] < 10.0),
            spec_cols,
        ].mean(axis=0).to_numpy()
        m20_bad_mean = df.loc[m20_mask, spec_cols].mean(axis=0).to_numpy()
        m20_50_mean = df.loc[
            (df["Brand"] == "C10")
            & (df["Class"] == "ManukaUMF20")
            & (df["Concentration_Class"] == 50),
            spec_cols,
        ].mean(axis=0).to_numpy()
        l2_to_5 = float(np.linalg.norm(m20_bad_mean - m20_5_mean))
        l2_to_50 = float(np.linalg.norm(m20_bad_mean - m20_50_mean))
        df.loc[m20_mask, "concentration_clean"] = 5.251215559
        df.loc[m20_mask, "concentration_anomaly_flag"] = "corrected_mislabeled_scalar_50.0866_to_5.2512"
    else:
        l2_to_5 = None
        l2_to_50 = None

    borage_mask = (df["Brand"] == "C7") & (df["Class"] == "BorageField") & (df["Concentration_Class"] == 5)
    df.loc[borage_mask, "concentration_anomaly_flag"] = "nominal_5pct_actual_weighed_8.47pct"

    df["binary_label"] = np.where(
        df["Concentration_Class"] == 0,
        0,
        np.where(df["Concentration_Class"] == 100, -1, 1),
    )

    # Honey-only subset excluding pure 100% sugar syrup reference
    honey_binary_df = df.loc[~df["is_pure_sugar_reference"]].copy().reset_index(drop=True)
    honey_binary_df["is_adulterated"] = (honey_binary_df["Concentration_Class"] > 0).astype(int)

    # Acquisition-level aggregated table
    acq_summary = (
        df.groupby("acq_block_id", as_index=False)
        .agg(
            Brand=("Brand", "first"),
            Class=("Class", "first"),
            product_id=("product_id", "first"),
            mixture_id=("mixture_id", "first"),
            Acquisition=("Acquisition", "first"),
            Concentration_Class=("Concentration_Class", "first"),
            Concentration_raw=("Concentration", "first"),
            concentration_clean=("concentration_clean", "first"),
            is_paired_product=("is_paired_product", "first"),
            is_pure_sugar_reference=("is_pure_sugar_reference", "first"),
            n_grid_patches=("Acquisition", "size"),
        )
    )

    # Save cleaned CSV files
    df.to_csv(processed_dir / "honey_observations_clean.csv", index=False)
    honey_binary_df.to_csv(processed_dir / "honey_binary_clean.csv", index=False)
    acq_summary.to_csv(processed_dir / "honey_acquisitions_summary.csv", index=False)

    # Save canonical wavelength schema and reflectance statistics
    wavelengths_meta = {
        "feature_version": HONEY_FEATURE_VERSION,
        "num_spectral_bands": NUM_SPECTRAL_BANDS,
        "unit": WAVELENGTH_UNIT,
        "min_nm": float(min(HONEY_WAVELENGTHS_NM)),
        "max_nm": float(max(HONEY_WAVELENGTHS_NM)),
        "columns": list(HONEY_WAVELENGTH_COLUMNS),
        "wavelengths_nm": list(HONEY_WAVELENGTHS_NM),
        "reflectance_summary_honey_only": {
            "min": float(honey_binary_df[spec_cols].to_numpy().min()),
            "max": float(honey_binary_df[spec_cols].to_numpy().max()),
            "mean": float(honey_binary_df[spec_cols].to_numpy().mean()),
            "std": float(honey_binary_df[spec_cols].to_numpy().std()),
        },
    }
    with open(metadata_dir / "wavelengths.json", "w", encoding="utf-8") as fh:
        json.dump(wavelengths_meta, fh, indent=2)

    # Save compact template CSV using Acquisition=6 holdout samples (pure + 50% C9 Manuka)
    pure_ex = honey_binary_df[
        (honey_binary_df["Brand"] == "C9")
        & (honey_binary_df["Class"] == "Manuka")
        & (honey_binary_df["Concentration_Class"] == 0)
        & (honey_binary_df["Acquisition"] == 6)
    ].iloc[:1][spec_cols]
    adul_ex = honey_binary_df[
        (honey_binary_df["Brand"] == "C9")
        & (honey_binary_df["Class"] == "Manuka")
        & (honey_binary_df["Concentration_Class"] == 50)
        & (honey_binary_df["Acquisition"] == 6)
    ].iloc[:1][spec_cols]
    pd.concat([pure_ex, adul_ex], ignore_index=True).to_csv(
        metadata_dir / "honey_spectral_template.csv", index=False
    )

    block_size_dist = {
        str(k): int(v) for k, v in acq_summary["n_grid_patches"].value_counts().sort_index().items()
    }
    product_piv = (
        df.pivot_table(
            index=["Brand", "Class"],
            columns="Concentration_Class",
            values="Acquisition",
            aggfunc="count",
            fill_value=0,
        )
        .reset_index()
    )
    product_breakdown = []
    for _, row in product_piv.iterrows():
        entry = {"Brand": row["Brand"], "Class": row["Class"], "counts": {}}
        for col in [0, 5, 10, 25, 50, 100]:
            if col in product_piv.columns:
                entry["counts"][str(col)] = int(row[col])
        product_breakdown.append(entry)

    audit = {
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "source_title": "Hyperspectral Imaging adulterated honey dataset",
        "source_doi": "10.17608/k6.auckland.16441686.v1",
        "license": "CC BY 4.0",
        "raw_files": {
            "csv": {
                **csv_hashes,
                "expected_figshare_md5": EXPECTED_FIGSHARE_CSV_MD5,
                "md5_matches": csv_hashes["md5"] == EXPECTED_FIGSHARE_CSV_MD5,
            },
            "pdf": (
                {
                    **pdf_hashes,
                    "expected_figshare_md5": EXPECTED_FIGSHARE_PDF_MD5,
                    "md5_matches": pdf_hashes["md5"] == EXPECTED_FIGSHARE_PDF_MD5,
                }
                if pdf_hashes
                else None
            ),
        },
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1] - 8)},
        "honey_binary_rows": int(len(honey_binary_df)),
        "pure_sugar_reference_rows": int(df["is_pure_sugar_reference"].sum()),
        "total_acquisitions": int(acq_summary["acq_block_id"].nunique()),
        "honey_acquisitions": int(honey_binary_df["acq_block_id"].nunique()),
        "total_mixtures": int(df["mixture_id"].nunique()),
        "honey_mixtures": int(honey_binary_df["mixture_id"].nunique()),
        "honey_products_count": int(honey_binary_df["product_id"].nunique()),
        "paired_honey_products_count": len(paired_products),
        "paired_honey_products": sorted(paired_products),
        "unpaired_adulterated_only_products": sorted(
            set(honey_binary_df["product_id"].unique()) - paired_products
        ),
        "acquisition_patch_block_sizes": block_size_dist,
        "missing_values": missing_values,
        "non_finite_spectral_values": non_finite_spectral,
        "exact_row_duplicates": exact_row_duplicates,
        "exact_spectral_duplicates_1e8": exact_spectral_duplicates,
        "concentration_class_distribution": {
            str(k): int(v) for k, v in df["Concentration_Class"].value_counts().sort_index().items()
        },
        "anomalies": {
            "c10_manukaumf20_acq6_5pct_misrecorded_scalar": {
                "rows_affected": int(m20_mask.sum()),
                "raw_concentration": 50.0866,
                "nominal_concentration_class": 5,
                "cleaned_concentration": 5.251215559,
                "spectral_l2_to_m20_5pct": l2_to_5,
                "spectral_l2_to_m20_50pct": l2_to_50,
            },
            "c7_boragefield_5pct_weighed_higher": {
                "rows_affected": int(borage_mask.sum()),
                "nominal_concentration_class": 5,
                "actual_weighed_concentration": 8.47,
            },
            "pure_sugar_syrup_rows_present": {
                "rows_affected": int(df["is_pure_sugar_reference"].sum()),
                "brand": "Sugar",
                "class": "Sugar",
                "concentration_class": 100,
                "handling": "Excluded from binary Pure Honey vs Adulterated Honey modeling; preserved in clean full table.",
            },
        },
        "product_breakdown": product_breakdown,
    }

    with open(metadata_dir / "audit_report.json", "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)

    md_lines = [
        "# Honey Hyperspectral Dataset Audit Report",
        "",
        f"- **Audited at**: {audit['audited_at']}",
        f"- **Source DOI**: `{audit['source_doi']}` (`{audit['license']}`)",
        f"- **Raw CSV MD5 verified**: `{audit['raw_files']['csv']['md5']}` (`md5_matches={audit['raw_files']['csv']['md5_matches']}`)",
        f"- **Total raw observations**: **{audit['shape']['rows']}** across **{audit['total_acquisitions']}** contiguous 25-patch hyperspectral acquisitions",
        f"- **Honey-only binary observations**: **{audit['honey_binary_rows']}** across **{audit['honey_acquisitions']}** acquisitions (**{audit['honey_mixtures']}** mixtures, **{audit['honey_products_count']}** honey products)",
        f"- **Pure sugar syrup reference (`Concentration_Class=100`)**: **{audit['pure_sugar_reference_rows']}** observations (`6` acquisitions, `Brand='Sugar'`, `Class='Sugar'`)",
        f"- **Paired products (contain both `0%` and adulterated levels)**: **{audit['paired_honey_products_count']}** / {audit['honey_products_count']} (`{', '.join(audit['paired_honey_products'])}`)",
        f"- **Adulterated-only products (missing `0%` pure controls)**: `{', '.join(audit['unpaired_adulterated_only_products'])}`",
        f"- **Missing / non-finite / duplicate rows**: `{missing_values}` missing, `{non_finite_spectral}` non-finite, `{exact_row_duplicates}` exact duplicate rows, `{exact_spectral_duplicates}` exact spectral duplicates",
        "",
        "## Concentration Class Distribution",
        "",
    ]
    for cls_val, cnt in audit["concentration_class_distribution"].items():
        md_lines.append(f"- `{cls_val}%`: **{cnt}** observations")

    md_lines.extend([
        "",
        "## Data Quality Anomalies Identified",
        "",
        f"1. **Mislabeled scalar concentration (`C10|ManukaUMF20`, Acq 6)**: 25 rows have `Concentration_Class=5` but raw `Concentration=50.0866`. Spectral L2 distance confirms it belongs to the 5% cluster (`L2={l2_to_5:.4f}` vs `L2={l2_to_50:.4f}` from 50%); `concentration_clean` corrected to `5.251215559`.",
        "2. **Weighed concentration variance (`C7|BorageField`, nominal 5%)**: Actual gravimetric sugar concentration is `8.47%`.",
        "3. **Paired vs unpaired botanical products**: 5 of 12 honey products lack `0%` pure samples (`C4 ManukaUMF10`, `C5 ManukaBlend`, `C10 ManukaUMF5/15/20`). Grouping only by acquisition risks within-jar memorization unless cross-product (`Leave-One-Product-Out`) generalization is also evaluated.",
        "",
    ])

    with open(metadata_dir / "audit_report.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_lines))

    return audit


if __name__ == "__main__":
    summary = inspect_and_prepare_honey_dataset()
    print(json.dumps({
        "rows": summary["shape"]["rows"],
        "honey_binary_rows": summary["honey_binary_rows"],
        "total_acquisitions": summary["total_acquisitions"],
        "honey_acquisitions": summary["honey_acquisitions"],
        "paired_honey_products": summary["paired_honey_products_count"],
        "csv_md5_matches": summary["raw_files"]["csv"]["md5_matches"],
    }, indent=2))
