# Honey Hyperspectral Dataset Audit Report

- **Audited at**: 2026-12-10T15:38:33.694313+00:00
- **Source DOI**: `10.17608/k6.auckland.16441686.v1` (`CC BY 4.0`)
- **Raw CSV MD5 verified**: `87e761a3b08fe24be73a19d6334c3295` (`md5_matches=True`)
- **Total raw observations**: **8675** across **347** contiguous 25-patch hyperspectral acquisitions
- **Honey-only binary observations**: **8525** across **341** acquisitions (**50** mixtures, **12** honey products)
- **Pure sugar syrup reference (`Concentration_Class=100`)**: **150** observations (`6` acquisitions, `Brand='Sugar'`, `Class='Sugar'`)
- **Paired products (contain both `0%` and adulterated levels)**: **7** / 12 (`C10|MultiFloral, C1|Clover, C7|BorageField, C7|Kamahi, C7|Rewarewa, C8|ManukaBlend, C9|Manuka`)
- **Adulterated-only products (missing `0%` pure controls)**: `C10|ManukaUMF15, C10|ManukaUMF20, C10|ManukaUMF5, C4|ManukaUMF10, C5|ManukaBlend`
- **Missing / non-finite / duplicate rows**: `0` missing, `0` non-finite, `0` exact duplicate rows, `0` exact spectral duplicates

## Concentration Class Distribution

- `0%`: **1050** observations
- `5%`: **1950** observations
- `10%`: **1800** observations
- `25%`: **1800** observations
- `50%`: **1925** observations
- `100%`: **150** observations

## Data Quality Anomalies Identified

1. **Mislabeled scalar concentration (`C10|ManukaUMF20`, Acq 6)**: 25 rows have `Concentration_Class=5` but raw `Concentration=50.0866`. Spectral L2 distance confirms it belongs to the 5% cluster (`L2=0.0248` vs `L2=0.8617` from 50%); `concentration_clean` corrected to `5.251215559`.
2. **Weighed concentration variance (`C7|BorageField`, nominal 5%)**: Actual gravimetric sugar concentration is `8.47%`.
3. **Paired vs unpaired botanical products**: 5 of 12 honey products lack `0%` pure samples (`C4 ManukaUMF10`, `C5 ManukaBlend`, `C10 ManukaUMF5/15/20`). Grouping only by acquisition risks within-jar memorization unless cross-product (`Leave-One-Product-Out`) generalization is also evaluated.
