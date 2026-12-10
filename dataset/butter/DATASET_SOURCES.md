# Butter Dataset Discovery & Provenance Report

**Audit Date:** 2026-12-10  
**Scope:** Autonomous search across public scientific and machine learning repositories for genuine, legally accessible, labelled Butter adulteration datasets (images, FTIR spectra, or laboratory measurements).

---

## 1. Repositories Queried

| Repository / Platform | Search Queries Executed | Method | Result Summary |
|---|---|---|---|
| **Zenodo** (`zenodo.org/api/records`) | `"butter" "adulteration"`, `butter margarine FTIR`, `milk fat adulteration`, `ghee adulteration` | REST API | Returned PDFs/articles and 1 code-only notebook (`19406871`); **no genuine butter image or FTIR data files**. |
| **Figshare** (`api.figshare.com/v2`) | `butter adulteration`, `butter margarine`, `ghee adulteration` | REST API | Returned supplementary `.docx`/`.pdf` docs (`26540882`, `25982492`) and 5 DSC summary `.xls` tables (`14317993`); **no sample-level butter image or FTIR dataset**. |
| **DataCite** (`api.datacite.org/dois`) | `butter adulteration`, `ghee adulteration`, `butter margarine`, `butter fat adulteration` (`resource-type-id=dataset`) | REST API | **0 butter adulteration datasets** indexed across Zenodo/Dryad/Mendeley/Dataverse. |
| **Harvard Dataverse** (`dataverse.harvard.edu/api/search`) | `butter adulteration`, `ghee adulteration`, `margarine butter FTIR` | REST API | Returned unrelated flour/chilli/FTIR datasets (`DVN/XKCEX3`, `DVN/CP4IVF`); **0 butter datasets**. |
| **Mendeley Data** (`data.mendeley.com`) | `"butter" ("adulteration" OR "margarine" OR "vanaspati" OR "ghee")` | Web search | Found `10.17632/rvc6b2cg3c.1` (*Texture Measurement of Butter Available on the Polish Market* — instrumental shear/firmness of retail butters, **no adulteration labels**). |
| **Hugging Face Datasets** (`huggingface.co/api/datasets`) | `butter`, `adulteration` | REST API | `butter` returned butterfly datasets; `ZohraT/adulteration_dataset_26_08_2021.csv` contains UV-Vis/NIR spectra (`399.40nm+`) without butter documentation/README. |
| **Kaggle** (`kaggle.com/datasets`) | `butter adulteration`, `ghee adulteration`, `dairy adulteration` | Web search & API probe | Public API returned `404` without auth; web search confirmed only milk/general food adulteration tabular datasets exist—no labelled butter image/FTIR dataset. |
| **Roboflow Universe** (`universe.roboflow.com`) | `butter OR ghee adulteration` | Web search | Only retail packaging detection projects (e.g., packaged butter/ghee brands), **no adulteration detection datasets**. |
| **GitHub** (`api.github.com`) | `butter adulteration`, `ai-adulteration-detection`, `QIBChemometrics` | REST API | `QIBChemometrics/FTIR-food-library` contains only 2 reference spectra each for `Lard` and `Refined vegetable fat` (not butter mixtures); `gizemtanriver/ai-adulteration-detection` contains audio/MFCC notebooks unrelated to butter. |

---

## 2. Detailed Assessment of Closest Candidates Inspected

### Candidate A: Figshare Article `14317993` — *Comparative analysis of butter thermal behavior in combination with bovine tallow*
- **Source URL:** https://doi.org/10.6084/m9.figshare.14317993.v1
- **License:** CC BY 4.0
- **Files:** `Table_1.xls`–`Table_5.xls`, `0101-2061-cta-fst32019-gf01.jpg`, `0101-2061-cta-fst32019-gf02.jpg`
- **Measurement Method:** Differential Scanning Calorimetry (DSC) thermal curve summaries.
- **Why Not Used for ML Training:** Aggregate summary tables and two published figure plots rather than sample-level images or raw FTIR spectra.

### Candidate B: Mendeley Data — *Texture Measurement of Butter Available on the Polish Market*
- **Source URL:** https://dx.doi.org/10.17632/rvc6b2cg3c.1
- **Measurement Method:** Instrumental texture analyzer (firmness, work of shear, penetration).
- **Why Not Used for ML Training:** Commercial retail butter comparison without intentional adulteration ground-truth labels (`pure` vs. `vanaspati`/`margarine`/`starch`) and without sample images.

### Candidate C: Zenodo Record `19406871` — *Ghee Adulteration based Deep Learning-Based Multimodal Attention Mechanism Code*
- **Source URL:** https://zenodo.org/records/19406871
- **License:** CC BY 4.0
- **Files:** `script.ipynb` (1.5 MB)
- **Why Not Used for ML Training:** Inspected `script.ipynb` directly; it references private Google Colab paths (`/content/milk quality.csv`, `/content/FINAL DATASET-16-02 Levelwise (1).csv`) that are not included in the Zenodo record.

### Candidate D: `QIBChemometrics/FTIR-food-library`
- **Source URL:** https://github.com/QIBChemometrics/FTIR-food-library
- **Measurement Method:** ATR-FTIR (diamond, 4 cm⁻¹ resolution).
- **Why Not Used for ML Training:** Contains only single reference spectra for pure ingredients (e.g., 2 `Lard` spectra, 2 `Refined vegetable fat` spectra), with no butter samples and no adulteration concentration mixtures.

---

## 3. Conclusion & Scientific Data-Gap Policy

- **Genuine Butter Adulteration Images Downloaded:** **0**
- **Genuine Butter Adulteration FTIR / Lab Datasets Downloaded:** **0**
- **Decision:** In strict compliance with FoodShield AI scientific integrity requirements:
  1. Retail/stock butter photographs were **not** scraped or relabelled as adulterated/pure.
  2. Synthetic images were **not** generated as fake experimental observations.
  3. Model training was **halted** rather than producing an unvalidated or fabricated classifier (`ml/models/butter_adulteration_model.joblib` intentionally does not exist).
  4. The complete independent dataset layout (`dataset/butter/`), dataset audit tool (`ml/inspect_butter_dataset.py`), group-aware training & explainability pipeline (`ml/train_butter_model.py`), and predictor (`ml/butter_detector.py`) are implemented and ready as soon as genuine laboratory-prepared Butter samples are placed in `dataset/butter/`.
