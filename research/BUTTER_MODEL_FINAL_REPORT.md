# FoodShield AI — Butter Adulteration Detection: Final Technical & Research Report

**Date:** 2026-12-10  
**Scope:** Autonomous scientific literature review, dataset discovery, independent pipeline engineering, FoodShield AI integration, and regression verification for Butter as the sixth food category.

---

## 1. Scientific Literature Discovered

A peer-reviewed literature survey was conducted and verified directly via PubMed E-utilities and Crossref APIs (`research/butter_literature_review.md`), covering 11 peer-reviewed publications and FSSAI DART regulatory guidelines:

- **FTIR / ATR-MIR Spectroscopy:** Akram et al. (2023, *Int. J. Food Properties*, DOI `10.1080/10942912.2022.2158860`) for vegetable oil in butter; Nurrulhidayah et al. (2015, *Int. J. Food Properties*, DOI `10.1080/10942912.2012.692224`) for lard in butter; Windarsih et al. (2021, *Int. J. Food Sci.*, DOI `10.1155/2021/8853358`) vibrational spectroscopy review.
- **Raman, Melting-Video & Portable NIR:** Uysal et al. (2013, *Food Chem.*, PMID `23993631`, DOI `10.1016/j.foodchem.2013.06.061`) for margarine in butter; Lohumi et al. (2018, *Anal. Bioanal. Chem.*, PMID `29934851`, DOI `10.1007/s00216-018-1189-1`) through-packaging SORS; Şehirli, Doğan & Doğan (2023, *J. Food Meas. Charact.*, DOI `10.1007/s11694-023-02115-z`) ML on butter-margarine melting videos; Medeiros et al. (2023, *Food Chem.*, PMID `37285626`, DOI `10.1016/j.foodchem.2023.136461`) portable NIR.
- **Forensic, Thermal & Volatile Methods:** Novais et al. (2024, *Food Addit. Contam. A*, PMID `39133515`, DOI `10.1080/19440049.2024.2387191`) NMR + SCIRA; Islam et al. (2022, *J. Food Drug Anal.*, PMID `39666304`, DOI `10.38212/2224-6614.3402`) DSC; Roy et al. (2022, *J. Sci. Food Agric.*, PMID `34997578`, DOI `10.1002/jsfa.11759`) flash-GC e-nose; Mor et al. (2022, *J. Food Sci. Technol.*, PMID `35872712`, DOI `10.1007/s13197-022-05496-z`) lipid constants & colour; Gemechu et al. (2021, *J. Food Prot.*, PMID `33320941`, DOI `10.4315/JFP-20-355`) supply-chain butter adulterants.
- **Regulatory Screening:** FSSAI DART manual (`https://www.eatrightindia.gov.in/dart/`) covering iodine spot screening for starch, HCl/H₂SO₄ dye checks, and gravimetric/GC-FAME limitations.

---

## 2. Dataset Sources Investigated

Systematically queried across **Zenodo**, **Figshare**, **DataCite**, **Harvard Dataverse**, **Mendeley Data**, **Hugging Face Datasets**, **Kaggle**, **Roboflow Universe**, and **GitHub** (`dataset/butter/DATASET_SOURCES.md`).

Closest non-qualifying or inaccessible candidates inspected:
- **Şehirli, Doğan & Doğan (2023)** (*Determination of margarine adulteration in butter by machine learning on melting video*, DOI `10.1007/s11694-023-02115-z`) — reports 30,000 melting-video images across 5 margarine adulteration classes, but is closed-access (`is_oa: False` via OpenAlex) with **no downloadable videos, frames, or public GitHub/Zenodo/Figshare/Mendeley dataset**.
- Figshare `14317993` (*Comparative analysis of butter thermal behavior in combination with bovine tallow*) — 5 summary DSC `.xls` tables and 2 plot images (not sample-level images or FTIR spectra).
- Mendeley Data `10.17632/rvc6b2cg3c.1` (*Texture Measurement of Butter Available on the Polish Market*) — instrumental texture parameters of commercial retail butter without adulteration labels.
- Zenodo `19406871` (*Ghee Adulteration based Deep Learning-Based Multimodal Attention Mechanism Code*) — Colab notebook only, referencing private `/content/*.csv` files not included in the record.
- GitHub `QIBChemometrics/FTIR-food-library` — 2 reference ATR-FTIR spectra each for Lard and Refined vegetable fat (not butter mixtures).

---

## 3. Dataset Licenses

All inspected external records carried open licenses (`CC BY 4.0` on Zenodo/Figshare), but none provided genuine labelled Butter adulteration images or mixture FTIR CSVs.

---

## 4. Number of Genuine Images Downloaded

- **0 genuine labelled Butter adulteration images** were available across public repositories.
- Following strict scientific integrity rules, no retail product images were scraped and no synthetic images were fabricated as training ground truth.

---

## 5. Number of Samples Per Class (`dataset/butter/`)

Measured by `python -m ml.inspect_butter_dataset` (`dataset/butter/metadata/inspection_report.json`):
- `pure`: **0**
- `adulterated`: **0**
- Total valid candidate images: **0** (`ready_for_training: false`).

---

## 6. Data Quality Assessment

Created `ml/inspect_butter_dataset.py` to automatically audit:
- Class sample counts and imbalance ratio
- Exact duplicates (SHA-256) and near-duplicates (64-bit dHash)
- Corrupted/unreadable image files
- Image dimension distribution
- Batch/sample grouping metadata (`dataset/butter/metadata/samples.csv`)

---

## 7. Preprocessing Methodology (`ml/butter_features.py`)

Independent Butter preprocessing & 92-dimensional feature extraction (`FEATURE_VERSION = "butter-handcrafted-v1"`):
- Longest side resized to `384 px`, `70%` central ROI crop, mild bilateral filter (`d=5, sigmaColor=30, sigmaSpace=5`).
- Features: 18 LAB/HSV colour moments (`mean`, `std`, `skew`), 48 normalized LAB `a*`/`b*` and HSV `H` histograms, 3 specular highlight/sheen ratios, 4 Sobel gradient statistics, 1 Laplacian variance sharpness metric, 10 rotation-invariant uniform LBP bins, and 8 GLCM texture statistics (0° and 90°).

---

## 8. Models Evaluated (Pipeline Architecture)

`ml/train_butter_model.py` implements comparative evaluation across three pipelines:
1. `StandardScaler + CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced"))`
2. `StandardScaler + RandomForestClassifier(n_estimators=250, class_weight="balanced")`
3. `StandardScaler + HistGradientBoostingClassifier`

With group-aware splitting (`GroupShuffleSplit` + `StratifiedGroupKFold`) when `batch_id`/`sample_id` metadata exists, falling back to `StratifiedTrainTestSplit` + `StratifiedKFold` otherwise.

---

## 9. Best Model Selected

- **Production Status:** **Not trained** (halted due to 0 genuine labelled training samples).
- **Pipeline Verification:** Tested end-to-end in an isolated `tempfile.TemporaryDirectory()` using temporary synthetic arrays (never saved to `ml/models/`); `rbf_svm` was selected by `StratifiedGroupKFold` (`GroupShuffleSplit` holdout) and verified clean export of `.joblib`, `butter_evaluation_report.json`, `butter_feature_config.json`, and `butter_model_metadata.json`.

---

## 10. Training and Validation Results

- **Production Trained Model:** None (`ml/models/butter_adulteration_model.joblib` intentionally absent).
- No fabricated metrics are reported.

---

## 11. Independent Test Results

- Production `butter_detector.get_status()` returned `trained: False`.
- Production `butter_detector.predict(...)` returned `success: False, model_trained: False` with an explicit explanation that genuine labelled images are required in `dataset/butter/`.

---

## 12. Known Limitations

1. **No Public Butter Adulteration Dataset:** Genuine experimental RGB images or FTIR spectra of butter adulterated with vanaspati, margarine, starch, artificial dyes, and excess moisture could not be sourced openly online.
2. **Physical Limits of RGB Screening:** Miscible lipid adulterants (vanaspati, lard, palm oil) can look visually indistinguishable from pure butter under varied lighting; accredited laboratory confirmation (ATR-FTIR, GC-FAME, DSC, NMR) remains necessary.
3. **Batch/Lighting Sensitivity:** Future genuine data collection must record `batch_id`/`sample_id` in `dataset/butter/metadata/samples.csv` to prevent same-sample photo leakage across splits.

---

## 13. Model Explainability Results

- **Training-Time Explainability (`ml/train_butter_model.py`):** Computes holdout `permutation_importance` (`n_repeats=10`, `f1_macro`) across all 92 named features and stores top 10 features in `butter_evaluation_report.json`.
- **Inference-Time Explainability (`ml/butter_detector.py`):** Computes z-score deviations against pure-butter reference statistics across LAB `b*` yellowness, HSV saturation/brightness, specular highlight ratio, Laplacian variance, and GLCM texture, emitting restrained screening cues explicitly labeled as preliminary visual indicators rather than chemical proof.

---

## 14. Flask Integration Results

- Registered `"butter"` in `config.py` (`FOOD_CATEGORIES`).
- Added `elif food_category == 'butter':` in `/upload` and `/api/predict` in `app.py`, plus `butter_model_ready` status check on `GET /upload` and `'butter'` handling in `view_result`.
- Verified `GET /`, `GET /upload`, `GET /api/categories` include Butter alongside the original 5 categories.

---

## 15. Frontend Integration Results

- Added dedicated Butter SVG icon (`templates/_icons.html`), dashboard card description (`templates/index.html`), and dynamic category tile + `#butterModelNotice` status banner (`templates/upload.html`, `static/css/style.css`) clearly stating when the Butter model is awaiting genuine training data instead of generating predictions.

---

## 16. Regression Test Results

Verified after final edits via Flask test client and `regression_snapshot.py`:
- `milk`, `turmeric`, `black_pepper`, `red_chilli`, and `cinnamon` all returned identical predictions (`14 / 14` checks matched `baseline_before.json`) and HTTP `200` on `POST /upload`.
- Existing routes (`/`, `/upload`, `/ftir-analysis`, `/dart`, `/history`, `/api/categories`, `/api/stats`) remain fully functional.

---

## 17. SHA-256 Protection Verification

Verified `15 / 15` protected file SHA-256 checksums identical before and after implementation:
- `ml/models/cinnamon_adulteration_svm.joblib`: `AE5C18593DF611D274D86717E1A745C4B6FAFDB4619C831A6F54B39D446FCB5B`
- `ml/models/red_chilli_adulteration_svm.joblib`: `609210BA8BA8AA8D526A7A68B5A46F4D14D1CD73AE207924D2A909F3738D3103`
- `ml/models/turmeric_adulteration_svm.joblib`: `4374E0C9E8C01E1BDA2DFB610750ED29B71881920255D1C27523F37FE60BEF45`
- `ml/models/turmeric_adulteration_svm_backup.joblib`: `4374E0C9E8C01E1BDA2DFB610750ED29B71881920255D1C27523F37FE60BEF45`
- `ml/models/turmeric_adulteration_svm_v2.joblib`: `AC6CABB15634486FFFF6AB92D99F790FD212F72EDB7871CFC6837E41B954C41A`
- `ml/models/turmeric_ftir_svm.joblib`: `708243F9FC35D9AC2D32251CD4F13F379DDA463E5640C34EB93D8BC9931D6D1B`
- `ml/models/turmeric_identity_best.keras`: `65BD267F86E2BB486F680E527CD041D12844F74E67A1291E8E9CC106E89E9588`
- Protected Python modules (`ml/detector.py`, `ml/ftir_detector.py`, `ml/fusion.py`, `ml/image_detector_v2.py`, `ml/knowledge_base.py`, `ml/milk_detector.py`, `ml/new_food_detector.py`, `ml/pepper_detector.py`): all 8 checksums identical.

---

## 18. Railway Deployment Readiness

- **No New Dependencies Required:** Uses existing `opencv-python-headless`, `numpy`, `scikit-learn`, and `joblib` already in `requirements.txt`.
- **Memory & Startup:** `ButterDetector` lazy-loads on prediction, adds negligible startup time/RAM, and an SVM/RandomForest `.joblib` on 92 features is typically <5 MB.
- **Deployment Hold:** Per deployment policy ("Do not deploy unvalidated models"), the unvalidated/untrained Butter model notice and research artifacts are ready locally and have **not** been pushed to Railway pending your approval and genuine Butter training data.
