"""
Comprehensive unit, validation, Flask UI/API integration, and protected-file
checksum regression tests for the Honey Hyperspectral Adulteration Screening module.
"""
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

import app
import config
import init_db
from ml.honey_detector import HoneyDetector, honey_detector
from ml.honey_features import (
    HONEY_WAVELENGTH_COLUMNS,
    NUM_SPECTRAL_BANDS,
    parse_spectral_csv,
)
from ml.inspect_honey_dataset import EXPECTED_FIGSHARE_CSV_MD5
from ml.knowledge_base import kb

ROOT = Path(__file__).resolve().parent.parent

PROTECTED_BASELINE_SHA256 = {
    "ml/models/cinnamon_adulteration_svm.joblib": "ae5c18593df611d274d86717e1a745c4b6fafdb4619c831a6f54b39d446fcb5b",
    "ml/models/red_chilli_adulteration_svm.joblib": "609210ba8ba8aa8d526a7a68b5a46f4d14d1cd73ae207924d2a909f3738d3103",
    "ml/models/turmeric_adulteration_svm.joblib": "4374e0c9e8c01e1bda2dfb610750ed29b71881920255d1c27523f37fe60bef45",
    "ml/models/turmeric_adulteration_svm_backup.joblib": "4374e0c9e8c01e1bda2dfb610750ed29b71881920255d1c27523f37fe60bef45",
    "ml/models/turmeric_adulteration_svm_v2.joblib": "ac6cabb15634486ffff6ab92d99f790fd212f72edb7871cfc6837e41b954c41a",
    "ml/models/turmeric_ftir_svm.joblib": "708243f9fc35d9ac2d32251cd4f13f379dda463e5640c34eb93d8bc9931d6d1b",
    "ml/models/turmeric_identity_best.keras": "65bd267f86e2bb486f680e527cd041d12844f74e67a1291e8e9cc106e89e9588",
    "ml/detector.py": "b735fd1569b4a482a8888cf1e1a27c49e39e9b468b0059c0e1c5f69941ced4d6",
    "ml/fusion.py": "bc3fb421abffe4f103e0f06ef8a22e31edcc7732eb1b922f3b748fa4c56f1b21",
    "ml/ftir_detector.py": "eae67367c7761224a1062f950d400a916f6c91feeec2343b1969e82baade04d3",
    "ml/image_detector_v2.py": "7e8c9e62ef9afd33a7bf61144dc54706e5f11e2c589cea6db4ab5dd7b5082d32",
    "ml/milk_detector.py": "cf998a73e8352bda50a2164c35cc322633357b32767e51fac1647ecbcc85de83",
    "ml/new_food_detector.py": "be3be97694fbd117cdba840e375b5f3da32170a11966f1931b976f995b80834c",
    "ml/pepper_detector.py": "d15717e538b94ab3905fd6ba50b2943f19320722ce4ee9d24a25911a658d37b2",
    "ml/butter_features.py": "4e147fa7ba8214009f7ee74ad95cada3907f19e41ab8e6d28352ecf3ad0a13ef",
    "ml/butter_detector.py": "e3a47b760808c1122fdc17fa01e2a2ea6c2433b4b09d0d332bb0ca429f5d3faf",
    "ml/train_butter_model.py": "b0df21f8f4eb43e2335427cb997b1eaff174f283d7a011c32254474c8541cf02",
    "ml/experimental_butter_pipeline.py": "9a193915d0f49d18a2a022d5f1cc31d72c53bd21f977a0adbd385f7602ec2351",
    "ml/experimental_butter_detector.py": "d3d770c119de001f99fcd8d4ede0e7aa02fbd1c93fae9bc62ccccb6f06cd597b",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def _isolated_flask_storage(tmp_dir: Path):
    tmp_dir = Path(tmp_dir)
    temp_db = tmp_dir / "honey_isolated.db"
    temp_uploads = tmp_dir / "uploads"
    temp_reports = tmp_dir / "reports"
    temp_uploads.mkdir(parents=True, exist_ok=True)
    temp_reports.mkdir(parents=True, exist_ok=True)

    orig = (
        config.DATABASE_PATH,
        app.DATABASE_PATH,
        init_db.DATABASE_PATH,
        kb.db_path,
        config.UPLOAD_FOLDER,
        app.UPLOAD_FOLDER,
        app.app.config.get("UPLOAD_FOLDER"),
        app.REPORTS_FOLDER,
    )
    config.DATABASE_PATH = app.DATABASE_PATH = init_db.DATABASE_PATH = kb.db_path = temp_db
    config.UPLOAD_FOLDER = app.UPLOAD_FOLDER = temp_uploads
    app.app.config["UPLOAD_FOLDER"] = str(temp_uploads)
    app.REPORTS_FOLDER = temp_reports
    init_db.init_database()
    try:
        yield temp_db, temp_uploads, temp_reports
    finally:
        (
            config.DATABASE_PATH,
            app.DATABASE_PATH,
            init_db.DATABASE_PATH,
            kb.db_path,
            config.UPLOAD_FOLDER,
            app.UPLOAD_FOLDER,
            app.app.config["UPLOAD_FOLDER"],
            app.REPORTS_FOLDER,
        ) = orig


class HoneyDatasetAndTrainingTests(unittest.TestCase):

    def test_raw_and_cleaned_dataset_integrity(self):
        audit_path = ROOT / "dataset" / "honey" / "metadata" / "audit_report.json"
        self.assertTrue(audit_path.exists())
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertEqual(audit["shape"]["rows"], 8675)
        self.assertEqual(audit["honey_binary_rows"], 8525)
        self.assertEqual(audit["pure_sugar_reference_rows"], 150)
        self.assertEqual(audit["total_acquisitions"], 347)
        self.assertEqual(audit["honey_acquisitions"], 341)
        self.assertEqual(audit["paired_honey_products_count"], 7)
        self.assertEqual(audit["missing_values"], 0)
        self.assertEqual(audit["exact_spectral_duplicates_1e8"], 0)
        self.assertEqual(audit["raw_files"]["csv"]["expected_figshare_md5"], EXPECTED_FIGSHARE_CSV_MD5)
        self.assertTrue(audit["raw_files"]["csv"]["md5_matches"])

        obs = pd.read_csv(ROOT / "dataset" / "honey" / "processed" / "honey_observations_clean.csv", low_memory=False)
        self.assertEqual(len(obs), 8675)
        # Ensure contiguous block IDs isolate the 2 replicates in C9 Manuka 10%
        self.assertEqual(obs["acq_block_id"].nunique(), 347)
        self.assertTrue((obs.groupby("acq_block_id").size() == 25).all())

    def test_saved_honey_model_artifacts_and_metrics_exist(self):
        required = [
            ROOT / "ml" / "models" / "honey_adulteration_model.joblib",
            ROOT / "ml" / "models" / "honey_evaluation_report.json",
            ROOT / "ml" / "models" / "honey_feature_config.json",
            ROOT / "ml" / "models" / "honey_model_metadata.json",
        ]
        for p in required:
            self.assertTrue(p.exists(), f"Missing honey artifact: {p}")

        report = json.loads((ROOT / "ml" / "models" / "honey_evaluation_report.json").read_text(encoding="utf-8"))
        lopo = report["cross_product_lopo_comparison"]
        for expected_model in (
            "LogisticRegression_SG1",
            "LinearSVM_SG1",
            "RBF_SVM_SG1",
            "RandomForest_SG1",
            "HistGradientBoosting_SG1",
            "ANN_MLP_SG1",
        ):
            self.assertIn(expected_model, lopo)
        self.assertFalse(report["concentration_viability"]["concentration_supported_in_inference"])
        self.assertGreaterEqual(report["cross_product_lopo_comparison"][report["best_model"]]["roc_auc"], 0.85)


class HoneyDetectorValidationTests(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmp_dir.name)
        self.template_df = pd.read_csv(ROOT / "dataset" / "honey" / "metadata" / "honey_spectral_template.csv")

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_detector_status_and_holdout_reference_predictions(self):
        self.assertTrue(honey_detector.is_trained())
        st = honey_detector.get_status()
        self.assertTrue(st["trained"])
        self.assertEqual(st["expected_bands"], 128)
        self.assertFalse(st["concentration_supported"])

        # Pure Acquisition 6 reference row
        pure_csv = self.tmp / "pure_ref.csv"
        self.template_df.iloc[[0]].to_csv(pure_csv, index=False)
        res_pure = honey_detector.predict_csv(pure_csv)
        self.assertTrue(res_pure["success"])
        self.assertEqual(res_pure["status"], "pure_like_reference")
        self.assertFalse(res_pure["is_adulterated"])
        self.assertIsNone(res_pure["concentration_estimate"])

        # 50% Adulterated Acquisition 6 row
        adul_csv = self.tmp / "adul_ref.csv"
        self.template_df.iloc[[1]].to_csv(adul_csv, index=False)
        res_adul = honey_detector.predict_csv(adul_csv)
        self.assertTrue(res_adul["success"])
        self.assertEqual(res_adul["status"], "adulteration_detected")
        self.assertTrue(res_adul["is_adulterated"])
        self.assertIsNone(res_adul["concentration_estimate"])

        # Multi-row batch CSV
        batch_res = honey_detector.predict_csv(ROOT / "dataset" / "honey" / "metadata" / "honey_spectral_template.csv")
        self.assertTrue(batch_res["success"])
        self.assertEqual(batch_res["row_count"], 2)

    def test_rejects_rgb_photos_and_malformed_spectral_inputs(self):
        # 1. Reject genuine image file
        img_res = honey_detector.predict(str(ROOT / "test_pepper.jpg"))
        self.assertFalse(img_res["success"])
        self.assertIn("RGB photograph", img_res["error"])

        # 2. Reject JPEG bytes renamed to .csv
        fake_csv = self.tmp / "disguised_photo.csv"
        fake_csv.write_bytes((ROOT / "test_pepper.jpg").read_bytes()[:256])
        disguised_res = honey_detector.predict_csv(fake_csv)
        self.assertFalse(disguised_res["success"])

        # 3. Reject wrong length (127 bands)
        short_res = honey_detector.predict_spectra([0.5] * 127)
        self.assertFalse(short_res["success"])
        self.assertIn("128", short_res["error"])

        # 4. Reject missing 'nm' units or reversed columns
        no_unit_df = self.template_df.copy()
        no_unit_df.columns = [c.replace("nm", "") for c in no_unit_df.columns]
        no_unit_csv = self.tmp / "missing_units.csv"
        no_unit_df.to_csv(no_unit_csv, index=False)
        self.assertFalse(honey_detector.predict_csv(no_unit_csv)["success"])

        rev_csv = self.tmp / "reversed_cols.csv"
        self.template_df[list(reversed(HONEY_WAVELENGTH_COLUMNS))].to_csv(rev_csv, index=False)
        self.assertFalse(honey_detector.predict_csv(rev_csv)["success"])

        # 5. Reject wrong explicit units parameter
        unit_err = honey_detector.predict_spectra(self.template_df.iloc[0].tolist(), units="cm-1")
        self.assertFalse(unit_err["success"])
        self.assertIn("unit", unit_err["error"].lower())

        # 6. Reject NaN, Inf, out-of-range, and flat spectrum
        vec = self.template_df.iloc[0].to_numpy(float)
        bad_nan = vec.copy()
        bad_nan[10] = np.nan
        self.assertFalse(honey_detector.predict_spectra(bad_nan)["success"])

        bad_range = vec.copy()
        bad_range[0] = 4.2
        self.assertFalse(honey_detector.predict_spectra(bad_range)["success"])

        self.assertFalse(honey_detector.predict_spectra([0.45] * NUM_SPECTRAL_BANDS)["success"])

    def test_ood_and_pure_sugar_syrup_return_inconclusive_without_fusion(self):
        rng = np.random.default_rng(123)
        noise_spec = rng.uniform(0.15, 0.85, size=128)
        noise_res = honey_detector.predict_spectra(noise_spec)
        self.assertTrue(noise_res["success"])
        self.assertEqual(noise_res["status"], "inconclusive")
        self.assertIsNone(noise_res["is_adulterated"])
        self.assertIsNone(noise_res["confidence"])
        self.assertTrue(noise_res["bypass_health_fusion"])
        self.assertFalse(noise_res["ood_check"]["in_distribution"])

        # Verify pure 100% sugar syrup row from dataset rejects cleanly as inconclusive (OOD)
        obs = pd.read_csv(ROOT / "dataset" / "honey" / "processed" / "honey_observations_clean.csv", low_memory=False)
        sugar_row = obs[obs["Concentration_Class"] == 100].iloc[0][list(HONEY_WAVELENGTH_COLUMNS)].to_numpy(float)
        sugar_res = honey_detector.predict_spectra(sugar_row)
        self.assertTrue(sugar_res["success"])
        self.assertEqual(sugar_res["status"], "inconclusive")
        self.assertTrue(sugar_res["bypass_health_fusion"])


class HoneyFlaskAndProtectedRegressionTests(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmp_dir.name)
        self.template_df = pd.read_csv(ROOT / "dataset" / "honey" / "metadata" / "honey_spectral_template.csv")

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_honey_ui_endpoints_and_health_fusion_bypass(self):
        with _isolated_flask_storage(self.tmp / "flask_honey"):
            client = app.app.test_client()

            home_html = client.get("/").get_data(as_text=True)
            self.assertIn("Honey", home_html)
            self.assertIn("Butter", home_html)

            up_html = client.get("/upload").get_data(as_text=True)
            self.assertIn("honeyModelNotice", up_html)
            self.assertIn("butterModelNotice", up_html)

            tmpl = client.get("/api/honey/template-csv")
            self.assertEqual(tmpl.status_code, 200)
            self.assertIn("399.40nm", tmpl.get_data(as_text=True))

            st = client.get("/api/honey/status")
            self.assertEqual(st.status_code, 200)
            self.assertTrue(st.get_json()["trained"])

            # 1. Reject RGB photo posted to /upload under honey category
            with open(ROOT / "test_pepper.jpg", "rb") as img_fh:
                bad_photo = client.post(
                    "/upload",
                    data={"food_category": "honey", "image": img_fh},
                    content_type="multipart/form-data",
                )
            self.assertEqual(bad_photo.status_code, 400)

            # 2. Pure-like reference CSV submission
            pure_buf = io.BytesIO(self.template_df.iloc[[0]].to_csv(index=False).encode("utf-8"))
            resp_pure = client.post(
                "/upload",
                data={"food_category": "honey", "image": (pure_buf, "pure_sample.csv")},
                content_type="multipart/form-data",
            )
            self.assertEqual(resp_pure.status_code, 200)
            html_pure = resp_pure.get_data(as_text=True)
            self.assertIn("Pure-Like Reference", html_pure)
            self.assertNotIn("Health Impact Assessment", html_pure)
            self.assertIn("10.17608/k6.auckland.16441686.v1", html_pure)

            # 3. OOD random spectrum via pasted spectral_text -> Inconclusive + no health fusion
            rng = np.random.default_rng(77)
            noise_str = ",".join(f"{v:.5f}" for v in rng.uniform(0.1, 0.9, size=128))
            resp_ood = client.post(
                "/upload",
                data={"food_category": "honey", "spectral_text": noise_str},
                content_type="multipart/form-data",
            )
            self.assertEqual(resp_ood.status_code, 200)
            html_ood = resp_ood.get_data(as_text=True)
            self.assertIn("Inconclusive", html_ood)
            self.assertNotIn("Health Impact Assessment", html_ood)

            # 4. Persisted result + text report download work cleanly
            res_view = client.get("/results/2")
            self.assertEqual(res_view.status_code, 200)
            self.assertIn("Inconclusive", res_view.get_data(as_text=True))
            dl = client.get("/download-report/2")
            self.assertEqual(dl.status_code, 200)
            self.assertIn("honey", dl.get_data(as_text=True).lower())

            # 5. JSON APIs validate and predict properly
            vec = self.template_df.iloc[1].tolist()
            api_ok = client.post("/api/honey/predict", json={"spectra": vec, "units": "nm"})
            self.assertEqual(api_ok.status_code, 200)
            self.assertEqual(api_ok.get_json()["status"], "adulteration_detected")

            api_bad = client.post("/api/predict", json={"food_category": "honey", "spectra": [0.5] * 10})
            self.assertEqual(api_bad.status_code, 400)

    def test_protected_files_byte_for_byte_unchanged(self):
        for rel_path, expected_hash in PROTECTED_BASELINE_SHA256.items():
            full_path = ROOT / rel_path
            self.assertTrue(full_path.exists(), f"Missing protected file: {rel_path}")
            self.assertEqual(_sha256(full_path), expected_hash, f"Protected file changed: {rel_path}")


if __name__ == "__main__":
    unittest.main()
