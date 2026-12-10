# Honey Adulteration Dataset Sources & License Record

## 1. Primary Dataset

- **Title**: Hyperspectral Imaging adulterated honey dataset
- **Authors**: Tessa Phillips, Bradley Coleman, Shunji Takano, Waleed Abdulla (The University of Auckland)
- **Publication / Repository**: University of Auckland Figshare (`https://auckland.figshare.com/articles/dataset/Hyperspectral_Imaging_adulterated_honey_dataset/16441686/1`)
- **DOI**: `10.17608/k6.auckland.16441686.v1`
- **License**: **Creative Commons Attribution 4.0 International (CC BY 4.0)** — `https://creativecommons.org/licenses/by/4.0/` (permits research and derivative software use with attribution).
- **Local Raw Files (`dataset/honey/raw/`)**:
  - `adulteration_dataset_26_08_2021.csv` — `13,248,930` bytes, MD5 `87e761a3b08fe24be73a19d6334c3295` (verified against Figshare API checksum)
  - `DatasetDescriptionAdulteration.pdf` — `273,912` bytes, MD5 `871bf8006b245020c9d00e66ae414bf0` (verified against Figshare API checksum)
- **Instrument & Acquisition Protocol**:
  - Camera: Surface Optics SOC-710 push-broom hyperspectral imager (`520 × 696` spatial resolution)
  - Spectral range: **128 wavelength bands** (`399.40nm` to `1063.79nm`, ~5 nm step)
  - Spatial segmentation: 5×5 ROI grid = **25 spectral observations per hyperspectral image acquisition**
  - Adulterant: Heated sugar syrup mixed sequentially to nominal `5%`, `10%`, `25%`, and `50%` gravimetric concentrations alongside `0%` pure honey and `100%` pure sugar syrup reference controls.

## 2. Associated Research Publications & Reference Implementations

1. **Original Dataset Paper**:
   - Tessa Phillips, Waleed Abdulla (2023). *A new honey adulteration detection approach using hyperspectral imaging and machine learning*. **European Food Research and Technology**, 249, 259–272. DOI: `10.1007/s00217-022-04113-9`
2. **Primary Research Article Reviewed**:
   - Esmael Ahmed (2024). *Detection of honey adulteration using machine learning*. **PLOS Digital Health**. DOI: `10.1371/journal.pdig.0000536` (`https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000536`)
   - Accompanying repo: `https://github.com/Esmael-Ahmed12/Adulteration` (`adulteration.csv`, identical 8,675×128 HSI dataset with an appended binary `Adultration` column).
3. **Additional Implementation Reference Reviewed**:
   - Oussama Jaouabi, *Honey-Adulteration-Detection* (`https://github.com/oussamajaouabi/Honey-Adulteration-Detection`)
   - Note on methodological limitation in reference repo: `model.py` uses an ungrouped random `train_test_split(X, y, test_size=0.25)` across rows, which splits the 25 adjacent 5×5 spatial patches from the same hyperspectral image across train and test sets and inflates apparent accuracy due to patch-level data leakage. FoodShield AI strictly prevents this via contiguous acquisition (`acq_block_id`), mixture (`mixture_id`), and product (`product_id`) grouping.
