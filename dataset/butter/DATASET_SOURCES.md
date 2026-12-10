# Butter Dataset Discovery, Candidate Audit & Collection Plan

**Audit Date:** 2026-12-10  
**Scope:** Investigation of *"Determination of margarine adulteration in butter by machine learning on melting video"* (2023) plus systematic search across Kaggle, Zenodo, Mendeley Data, Figshare, Harvard Dataverse, DataCite, Hugging Face, Roboflow Universe, university institutional repositories, and GitHub.

---

## 1. Candidate Dataset Audit Table

| Dataset / Study Name | Source URL | Download URL | License | Samples | Available Classes | Labelling Methodology | Experimentally Verified? | Images / Videos Downloadable? | Usable? |
|---|---|---|---|---:|---|---|---|---|---|
| **Şehirli, Doğan & Doğan (2023)** — *Determination of margarine adulteration in butter by machine learning on melting video* | https://doi.org/10.1007/s11694-023-02115-z | None published openly (`is_oa: False`, closed access on SpringerLink; no ESM/GitHub/Zenodo/Figshare/Mendeley link) | All rights reserved (Springer Nature) | 30,000 video-derived images reported in paper | 5 margarine adulteration levels | Laboratory-blended butter & margarine melting videos | Yes (in paper), but **not publicly released** | **No** (not downloadable without author permission) | **No** |
| **Figshare 14317993** — *Comparative analysis of butter thermal behavior in combination with bovine tallow* | https://doi.org/10.6084/m9.figshare.14317993.v1 | https://ndownloader.figshare.com/files/27259594 (plus 6 other files) | CC BY 4.0 | 5 `.xls` summary tables + 2 DSC curve `.jpg` plots | Butter + bovine tallow mixtures | Laboratory DSC thermal profiling | Yes (summary DSC tables only) | **No sample images or videos** (only 2 plot figures) | **No** |
| **Mendeley Data `rvc6b2cg3c.1`** — *Texture Measurement of Butter Available on the Polish Market* | https://dx.doi.org/10.17632/rvc6b2cg3c.1 | https://data.mendeley.com/datasets/rvc6b2cg3c/1 | CC BY 4.0 (Mendeley public dataset) | Commercial Polish butter retail samples | Retail brands (no adulteration classes) | Instrumental texture analyzer (firmness, shear, penetration) | Texture only; **no adulteration labels** | **No images or videos** (tabular measurements only) | **No** |
| **Zenodo 19406871** — *Ghee Adulteration based Deep Learning-Based Multimodal Attention Mechanism Code* | https://zenodo.org/records/19406871 | https://zenodo.org/api/records/19406871/files/script.ipynb/content | CC BY 4.0 | 0 data files (`script.ipynb` only; references private `/content/*.csv`) | N/A | N/A | Unverifiable (dataset omitted from archive) | **No images, videos, or CSV data** | **No** |
| **GitHub `QIBChemometrics/FTIR-food-library`** | https://github.com/QIBChemometrics/FTIR-food-library | https://raw.githubusercontent.com/QIBChemometrics/FTIR-food-library/main/FTIR_Library_Spectra.csv | Open repo (`LICENSE` file) | 2 `Lard`, 2 `Refined vegetable fat` spectra (no butter samples) | Reference ingredients only | ATR-FTIR (diamond, 4 cm⁻¹) | Reference library only; no butter mixtures | **No** (no butter samples or images) | **No** |
| **Figshare 26540882** — *Investigation of fraud in the production of butter* (Novais et al., 2024) | https://doi.org/10.6084/m9.figshare.26540882.v1 | https://ndownloader.figshare.com/files/48357632 | CC BY 4.0 | 1 supplementary `.docx` (`tfac_a_2387191_sm5770.docx`) | Forensic case study | NMR + SCIRA (21 seized samples in article) | Document supplement only | **No images, videos, or raw spectra** | **No** |
| **Figshare 25982492** — *CTAB DNA Extraction... Lard Content in Cheese and Butter* | https://doi.org/10.6084/m9.figshare.25982492.v1 | https://ndownloader.figshare.com/files/46863653 | CC BY 4.0 | 1 supplementary `.pdf` (`lfbt_a_2345054_sm9782.pdf`) | PCR assay supplement | Real-time PCR | Document supplement only | **No images, videos, or raw spectra** | **No** |
| **Hugging Face `ZohraT/adulteration_dataset_26_08_2021.csv`** | https://huggingface.co/datasets/ZohraT/adulteration_dataset_26_08_2021.csv | https://huggingface.co/datasets/ZohraT/adulteration_dataset_26_08_2021.csv/resolve/main/adulteration_dataset_26_08_2021.csv | Unspecified (no README) | UV-Vis/NIR CSV (`399.40nm+`) | `Brand`, `Concentration_Class` | Missing documentation / food matrix unconfirmed | **Unverified** (missing matrix & protocol docs) | **No images or videos** | **No** |

---

## 2. Repositories Queried Without Matching Butter Image/Melting Datasets

- **Kaggle:** Searched `"butter adulteration"`, `"ghee adulteration"`, `"dairy adulteration"` (public API returned `404` without credentials; web search confirmed only tabular milk/general food adulteration CSVs, no labelled butter image or melting-video datasets).
- **Harvard Dataverse & DataCite:** Searched `butter adulteration`, `ghee adulteration`, `butter margarine`, `butter fat adulteration` — 0 butter datasets returned.
- **Roboflow Universe:** Searched `butter OR ghee adulteration` — only commercial retail packaging object detection projects exist, 0 adulteration detection datasets.
- **GitHub (`Sehirli margarine`, `butter melting adulteration`, `tereyagi margarine`, `butter adulteration`) & Karabük / Bozok institutional searches:** 0 public repositories hosting the Şehirli et al. (2023) melting videos or any labelled butter image dataset.

---

## 3. Documented Plan for Collecting Real Samples & Creating Verified Labels

Because no authentic, legally accessible, labelled Butter adulteration image or melting-video dataset is publicly downloadable, model training is **stopped** in compliance with scientific integrity requirements. Below is the verified laboratory data collection protocol required before running `python -m ml.train_butter_model`:

### Option A — Request Author Dataset (Şehirli et al., 2023)
1. Contact the corresponding author (Eftâl Şehirli, Karabük University; DOI `10.1007/s11694-023-02115-z`) requesting research/educational access to the raw melting videos or ROI frame dataset under written academic usage permission.
2. If granted:
   - Store original videos under `dataset/butter/raw/` and extract frames into `dataset/butter/pure/` and class-specific folders (`dataset/butter/margarine_10/`, etc., or `adulterated/`).
   - Assign the **exact same `batch_id`** to all frames extracted from the same physical melting video so `GroupShuffleSplit` and `StratifiedGroupKFold` in `ml/train_butter_model.py` guarantee zero frame-level train/test leakage.

### Option B — Controlled In-House Laboratory Sample Acquisition
1. **Verified Base Matrices:**
   - Obtain at least **5–8 distinct commercial/dairy pure butter batches** (with batch/lot codes and nutritional labels; ideally verified via refractive index / iodine test / gravimetric moisture ≤16% or accredited lab GC-FAME check).
   - Obtain reference adulterants: commercial margarine, hydrogenated vegetable fat (**vanaspati**), food-grade starch, and permitted/non-permitted control dyes (for research-only non-consumption samples).
2. **Controlled Preparation & Gravimetric Ground Truth:**
   - Prepare weighed mixtures at documented w/w concentrations (e.g., **0% pure**, **10%**, **20%**, **30%**, **50%** w/w) by gentle warming (~40–45 °C), thorough homogenization, and standardized cooling (4 °C for 2 hours) so physical structure reflects real emulsion mixing.
   - Assign a unique physical `batch_id` to every prepared sample batch (minimum **15–20 independent physical batches per class** so holdout evaluation is not memorizing lighting/containers).
3. **Standardized Image & Optional Melting Capture:**
   - Photograph each physical batch from multiple angles/surfaces under controlled diffuse lighting (avoiding direct specular glare), plus record ambient/sample temperature.
   - Save images in `dataset/butter/<class_label>/` (preserving original filenames and detailed adulterant/concentration class folders rather than collapsing everything blindly).
   - Record every image in `dataset/butter/metadata/samples.csv` with:
     `filename,batch_id,source,source_url,label,adulterant,concentration,verification_method`
4. **Validation & Training Execution:**
   - Run `python -m ml.inspect_butter_dataset` to verify zero corrupted files, duplicate audit, class balance, and `unique_batches >= 10` per class.
   - Run `python -m ml.train_butter_model` to execute group-aware splitting (`GroupShuffleSplit` + `StratifiedGroupKFold`) and generate validated artifacts in `ml/models/`.
