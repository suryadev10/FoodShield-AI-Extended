# Honey Hyperspectral Dataset (`dataset/honey/`)

## Directory Structure

- `raw/` *(gitignored locally to keep repository compact)* — Original Figshare CSV (`adulteration_dataset_26_08_2021.csv`) and `DatasetDescriptionAdulteration.pdf`.
- `processed/` *(gitignored; regenerated reproducibly via `python -m ml.inspect_honey_dataset`)*:
  - `honey_observations_clean.csv` — All **8,675** rows with `acq_block_id` (`0..346`), `mixture_id`, `product_id`, `is_paired_product`, `is_pure_sugar_reference`, and cleaned `concentration_clean`.
  - `honey_binary_clean.csv` — **8,525** honey observations (`341` acquisitions, `12` honey products) excluding the `150` pure `100%` sugar syrup control rows.
  - `honey_acquisitions_summary.csv` — One summary row per 25-patch hyperspectral image acquisition (`347` rows total).
- `metadata/`:
  - `audit_report.json` / `audit_report.md` — Full machine-verifiable dataset integrity audit and anomaly log.
  - `wavelengths.json` — Exact ordered 128 spectral band names (`399.40nm`..`1063.79nm`) and reflectance statistics.
  - `honey_spectral_template.csv` — Minimal CSV format reference containing held-out `Acquisition == 6` C9 Manuka (`0%` and `50%`) schema examples.

## Critical Audit Findings & Limitations

1. **8,675 rows ≠ 8,675 independent honey jars**: The 8,675 rows come from **347 hyperspectral acquisitions** (`25` 5×5 grid patches per image) spanning only **12 New Zealand honey products across 7 anonymised brands** (`C1, C4, C5, C7, C8, C9, C10`) plus **1 pure sugar syrup reference (`Sugar`, `100%`, 150 rows)**.
2. **Contiguous image ID requirement**: Two distinct experimental replicates exist in `C9 Manuka` at `Concentration_Class=10, Concentration=10.0` with overlapping `Acquisition` numbers `1..6`. Grouping strictly by contiguous 25-row acquisition blocks (`acq_block_id`) cleanly isolates all `347` images.
3. **Unpaired products**: Only **7 of 12** honey products contain `0%` pure controls (`C1 Clover`, `C7 BorageField`, `C7 Kamahi`, `C7 Rewarewa`, `C8 ManukaBlend`, `C9 Manuka`, `C10 MultiFloral`; `N = 5,700` rows), whereas `C4 ManukaUMF10`, `C5 ManukaBlend`, and `C10 ManukaUMF5/15/20` contain **only adulterated levels** (`5–50%`).
4. **Concentration metadata anomalies**: `C10 ManukaUMF20` `Acquisition == 6` (`Concentration_Class == 5`, 25 rows) erroneously lists `Concentration = 50.0866` even though its spectral L2 distance matches `5%` (`0.0248`) rather than `50%` (`0.8617`); cleaned to `5.251215559`. `C7 BorageField` nominal `5%` weighs `8.47%`.
5. **Scientific scope limitation**: Random/acquisition-level splits overestimate cross-brand generalization (`~92–99%`) due to shared jar/botanical optical baselines. True cross-product validation (`Leave-One-Product-Out` on Savitzky–Golay 1st derivatives) establishes realistic screening performance for **binary sugar-adulteration detection** while showing that **exact `%` concentration classification does not generalize reliably across unseen honey varieties**.
