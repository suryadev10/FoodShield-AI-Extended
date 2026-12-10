"""
Unit tests for the isolated experimental Butter adulterant-recognition pipeline
and regression tests protecting the five existing FoodShield AI models.

Uses isolated temporary directories only during unit tests and cleans up
automatically; never writes trained artifacts to ml/models/ or real datasets.
"""
from contextlib import contextmanager
import csv
import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

import app
import config
import init_db
from ml.experimental_butter_detector import ExperimentalButterDetector, experimental_butter_detector
from ml.experimental_butter_pipeline import (
    EXPERIMENTAL_STATUS_TEXT,
    discover_experimental_adulterant_samples,
    train_experimental_adulterant_model,
)
from ml.knowledge_base import kb

ROOT = Path(__file__).resolve().parent.parent

EXPECTED_PROTECTED_HASHES = {
    "ml/models/cinnamon_adulteration_svm.joblib": "ae5c18593df611d274d86717e1a745c4b6fafdb4619c831a6f54b39d446fcb5b",
    "ml/models/red_chilli_adulteration_svm.joblib": "609210ba8ba8aa8d526a7a68b5a46f4d14d1cd73ae207924d2a909f3738d3103",
    "ml/models/turmeric_adulteration_svm.joblib": "4374e0c9e8c01e1bda2dfb610750ed29b71881920255d1c27523f37fe60bef45",
    "ml/models/turmeric_adulteration_svm_backup.joblib": "4374e0c9e8c01e1bda2dfb610750ed29b71881920255d1c27523f37fe60bef45",
    "ml/models/turmeric_adulteration_svm_v2.joblib": "ac6cabb15634486ffff6ab92d99f790fd212f72edb7871cfc6837e41b954c41a",
    "ml/models/turmeric_ftir_svm.joblib": "708243f9fc35d9ac2d32251cd4f13f379dda463e5640c34eb93d8bc9931d6d1b",
    "ml/models/turmeric_identity_best.keras": "65bd267f86e2bb486f680e527cd041d12844f74e67a1291e8e9cc106e89e9588",
}


@contextmanager
def _isolated_flask_storage(tmp_dir: Path):
    """Redirect app DB and upload folder into tmp_dir for isolated Flask tests."""
    tmp_dir = Path(tmp_dir)
    temp_db = tmp_dir / "isolated_test.db"
    temp_uploads = tmp_dir / "uploads"
    temp_uploads.mkdir(parents=True, exist_ok=True)

    orig_db = config.DATABASE_PATH
    orig_app_db = app.DATABASE_PATH
    orig_init_db = init_db.DATABASE_PATH
    orig_kb = kb.db_path
    orig_cfg_up = config.UPLOAD_FOLDER
    orig_app_up = app.UPLOAD_FOLDER
    orig_flask_up = app.app.config.get("UPLOAD_FOLDER")

    config.DATABASE_PATH = app.DATABASE_PATH = init_db.DATABASE_PATH = kb.db_path = temp_db
    config.UPLOAD_FOLDER = app.UPLOAD_FOLDER = temp_uploads
    app.app.config["UPLOAD_FOLDER"] = str(temp_uploads)
    init_db.init_database()
    try:
        yield temp_db, temp_uploads
    finally:
        config.DATABASE_PATH = orig_db
        app.DATABASE_PATH = orig_app_db
        init_db.DATABASE_PATH = orig_init_db
        kb.db_path = orig_kb
        config.UPLOAD_FOLDER = orig_cfg_up
        app.UPLOAD_FOLDER = orig_app_up
        app.app.config["UPLOAD_FOLDER"] = orig_flask_up


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_textured_image(path, bgr, seed, pattern="smooth"):
    rng = np.random.default_rng(seed)
    img = np.full((110, 110, 3), bgr, dtype=np.int16)
    noise = rng.integers(-8, 9, size=img.shape, dtype=np.int16)
    img = img + noise
    if pattern == "stripes":
        img[:, ::6, :] += 25
    elif pattern == "speckled":
        img[::5, ::5, :] -= 35
    img = np.clip(img, 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), img)


class ExperimentalButterUnitTests(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmp_dir.name)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def _build_fixture_dataset(self, classes_spec, include_duplicate=False, include_corrupted=False):
        data_dir = self.tmp / "experimental_adulterants"
        if data_dir.exists():
            shutil.rmtree(data_dir)
        meta_dir = data_dir / "metadata"
        meta_dir.mkdir(parents=True)
        rows = []

        for cls_name, bgr, pattern, n_samples in classes_spec:
            cdir = data_dir / cls_name
            cdir.mkdir(parents=True)
            for i in range(n_samples):
                fname = f"{cls_name}_{i}.png"
                _make_textured_image(cdir / fname, bgr, seed=i + len(cls_name) * 100, pattern=pattern)
                rows.append({
                    "filename": f"{cls_name}/{fname}",
                    "batch_id": f"{cls_name}_batch_{i // 2}",
                    "label": cls_name,
                })

            if include_duplicate and cls_name == classes_spec[0][0]:
                dup_name = f"{cls_name}_dup.png"
                shutil.copyfile(cdir / f"{cls_name}_0.png", cdir / dup_name)
                rows.append({
                    "filename": f"{cls_name}/{dup_name}",
                    "batch_id": f"{cls_name}_batch_0",
                    "label": cls_name,
                })

            if include_corrupted and cls_name == classes_spec[0][0]:
                bad_name = f"{cls_name}_corrupt.png"
                (cdir / bad_name).write_bytes(b"not-a-valid-image")

        with open(meta_dir / "samples.csv", "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["filename", "batch_id", "label"])
            writer.writeheader()
            writer.writerows(rows)

        return data_dir

    def test_untrained_detector_status_and_no_model_artifact(self):
        self.assertFalse(experimental_butter_detector.is_trained())
        status = experimental_butter_detector.get_status()
        self.assertFalse(status["trained"])
        self.assertFalse(status["authenticates_butter"])
        self.assertEqual(status["notice"], EXPERIMENTAL_STATUS_TEXT)
        pred = experimental_butter_detector.predict(ROOT / "test_pepper.jpg")
        self.assertFalse(pred["success"])
        self.assertFalse(pred["model_trained"])

    def test_rejects_pure_label_and_minimum_data_checks(self):
        pure_dir = self._build_fixture_dataset([
            ("pure", (180, 235, 250), "smooth", 10),
            ("margarine", (175, 220, 240), "smooth", 10),
        ])
        with self.assertRaisesRegex(ValueError, "Disallowed label 'pure'"):
            discover_experimental_adulterant_samples(
                pure_dir, min_samples_per_class=6, min_batches_per_class=2
            )

        single_dir = self._build_fixture_dataset([("margarine", (175, 220, 240), "smooth", 12)])
        with self.assertRaisesRegex(ValueError, ">= 2 distinct adulterant classes"):
            discover_experimental_adulterant_samples(
                single_dir, min_samples_per_class=6, min_batches_per_class=2
            )

        small_dir = self._build_fixture_dataset([
            ("margarine", (175, 220, 240), "smooth", 4),
            ("palm_oil", (30, 120, 245), "stripes", 4),
        ])
        with self.assertRaisesRegex(ValueError, "Insufficient samples per class"):
            discover_experimental_adulterant_samples(
                small_dir, min_samples_per_class=10, min_batches_per_class=2
            )

    def test_duplicate_and_corrupted_detection_plus_group_split_and_artifacts(self):
        data_dir = self._build_fixture_dataset(
            [
                ("margarine", (170, 225, 245), "smooth", 12),
                ("vanaspati", (220, 232, 235), "speckled", 12),
                ("palm_oil", (30, 110, 245), "stripes", 12),
                ("coconut_oil", (245, 248, 250), "smooth", 12),
            ],
            include_duplicate=True,
            include_corrupted=True,
        )

        samples, audit = discover_experimental_adulterant_samples(
            data_dir, min_samples_per_class=10, min_batches_per_class=5
        )
        self.assertEqual(len(audit["corrupted_skipped"]), 1)
        self.assertEqual(len(audit["exact_duplicates_removed"]), 1)
        self.assertTrue(audit["grouped_by_batch"])
        self.assertEqual(len(samples), 48)

        m_path = self.tmp / "experimental_butter_adulterant_model.joblib"
        r_path = self.tmp / "experimental_butter_evaluation_report.json"
        fc_path = self.tmp / "experimental_butter_feature_config.json"
        md_path = self.tmp / "experimental_butter_model_metadata.json"

        bundle, metrics = train_experimental_adulterant_model(
            dataset_dir=data_dir,
            model_path=m_path,
            report_path=r_path,
            feature_config_path=fc_path,
            metadata_path=md_path,
            min_samples_per_class=10,
            min_batches_per_class=5,
        )

        self.assertTrue(m_path.exists())
        self.assertTrue(r_path.exists())
        self.assertTrue(fc_path.exists())
        self.assertTrue(md_path.exists())
        self.assertEqual(metrics["split_strategy"], "GroupShuffleSplit")
        self.assertEqual(metrics["cv_strategy"], "StratifiedGroupKFold")
        self.assertTrue(metrics["group_leakage_verified"])
        self.assertFalse(metrics["authenticates_butter"])
        self.assertEqual(set(metrics["classes"]), {"margarine", "vanaspati", "palm_oil", "coconut_oil"})
        self.assertEqual(len(metrics["confusion_matrix"]), 4)
        for cls_name in metrics["classes"]:
            self.assertIn(cls_name, metrics["per_class_metrics"])

        detector = ExperimentalButterDetector(m_path)
        self.assertTrue(detector.is_trained())

        # In-distribution material test
        in_res = detector.predict(data_dir / "palm_oil" / "palm_oil_0.png")
        self.assertTrue(in_res["success"])
        self.assertFalse(in_res["authenticates_butter"])
        self.assertTrue(in_res["bypass_health_fusion"])
        self.assertIsNone(in_res["is_adulterated"])
        self.assertIsNone(in_res["is_pure_butter"])
        self.assertEqual(in_res["notice"], EXPERIMENTAL_STATUS_TEXT)
        self.assertIn(in_res["status"], ("experimental_material_match", "inconclusive"))

        # Strongly out-of-distribution image (blue-violet noisy checkerboard) -> inconclusive
        ood_path = self.tmp / "ood_sample.png"
        ood_img = np.zeros((110, 110, 3), dtype=np.uint8)
        ood_img[:, :, 0] = 240  # bright blue channel absent from all fats
        ood_img[::4, :, 2] = 220
        cv2.imwrite(str(ood_path), ood_img)
        ood_res = detector.predict(ood_path)
        self.assertTrue(ood_res["success"])
        self.assertEqual(ood_res["status"], "inconclusive")
        self.assertEqual(ood_res["prediction"], "inconclusive")
        self.assertIsNone(ood_res["matched_adulterant_material"])
        self.assertIsNone(ood_res["is_adulterated"])
        self.assertIsNone(ood_res["is_pure_butter"])
        self.assertTrue(ood_res["bypass_health_fusion"])
        self.assertEqual(ood_res["notice"], EXPERIMENTAL_STATUS_TEXT)

    def test_flask_bypasses_health_fusion_and_displays_experimental_notice(self):
        data_dir = self._build_fixture_dataset([
            ("margarine", (170, 225, 245), "smooth", 12),
            ("palm_oil", (30, 110, 245), "stripes", 12),
        ])
        m_path = self.tmp / "experimental_butter_adulterant_model.joblib"
        train_experimental_adulterant_model(
            dataset_dir=data_dir,
            model_path=m_path,
            report_path=self.tmp / "r.json",
            feature_config_path=self.tmp / "fc.json",
            metadata_path=self.tmp / "md.json",
            min_samples_per_class=10,
            min_batches_per_class=5,
        )

        orig_exp = app.experimental_butter_detector
        app.experimental_butter_detector = ExperimentalButterDetector(m_path)

        try:
            with _isolated_flask_storage(self.tmp / "flask_iso"):
                client = app.app.test_client()
                up_page = client.get("/upload").get_data(as_text=True)
                self.assertIn(EXPERIMENTAL_STATUS_TEXT, up_page)

                with open(data_dir / "palm_oil" / "palm_oil_0.png", "rb") as fh:
                    resp = client.post(
                        "/upload",
                        data={
                            "food_category": "butter",
                            "chemical_test_type": "vanaspati",
                            "chemical_result": "positive",
                            "image": fh,
                        },
                        content_type="multipart/form-data",
                    )
                self.assertEqual(resp.status_code, 200)
                html = resp.get_data(as_text=True)
                self.assertIn(EXPERIMENTAL_STATUS_TEXT, html)
                self.assertNotIn("Health Impact Assessment", html)
                self.assertNotIn("Possible Adulteration", html)
                self.assertNotIn("No Adulteration Detected", html)
        finally:
            app.experimental_butter_detector = orig_exp


class ProtectedModelsRegressionTests(unittest.TestCase):

    def test_protected_model_hashes_unchanged(self):
        for rel_path, expected_hash in EXPECTED_PROTECTED_HASHES.items():
            full_path = ROOT / rel_path
            self.assertTrue(full_path.exists(), f"Missing protected model: {rel_path}")
            self.assertEqual(_sha256(full_path), expected_hash, f"Hash changed: {rel_path}")
        self.assertFalse((ROOT / "ml/models/experimental_butter_adulterant_model.joblib").exists())
        self.assertFalse((ROOT / "ml/models/butter_adulteration_model.joblib").exists())

    def test_four_local_protected_models_produce_identical_predictions(self):
        from ml.ftir_detector import ftir_detector
        from ml.image_detector_v2 import turmeric_detector_v2
        from ml.milk_detector import predict as milk_predict
        from ml.new_food_detector import chilli_detector, cinnamon_detector

        milk_res = milk_predict(str(ROOT / "test_pepper.jpg"))
        self.assertEqual(milk_res["status"], "suspected_adulterated")
        self.assertEqual(milk_res["confidence"], 95)

        turmeric_res = turmeric_detector_v2.predict(str(ROOT / "test_pepper.jpg"))
        self.assertTrue(turmeric_res["success"])
        self.assertEqual(turmeric_res["adulteration_percentage"], 3)

        ftir_res = ftir_detector.predict_csv(ROOT / "ftir_test_sample.csv")
        self.assertEqual(ftir_res[0]["predicted_level"], 0)

        chilli_res = chilli_detector.predict(str(ROOT / "test_pepper.jpg"))
        self.assertTrue(chilli_res["success"])
        self.assertEqual(chilli_res["predicted_class"], "rice_hulls_15")

        cinnamon_res = cinnamon_detector.predict(str(ROOT / "test_pepper.jpg"))
        self.assertTrue(cinnamon_res["success"])
        self.assertEqual(cinnamon_res["predicted_class"], "walnut_shell_18")

        # Verify Flask /upload route still functions inside an isolated storage directory
        with tempfile.TemporaryDirectory() as reg_tmp:
            with _isolated_flask_storage(Path(reg_tmp)):
                client = app.app.test_client()
                for cat in ("milk", "turmeric", "red_chilli", "cinnamon"):
                    with open(ROOT / "test_pepper.jpg", "rb") as fh:
                        r = client.post("/upload", data={"food_category": cat, "image": fh}, content_type="multipart/form-data")
                    self.assertEqual(r.status_code, 200, f"Flask /upload regression failed for {cat}")

    def test_black_pepper_live_prediction(self):
        from ml.pepper_detector import black_pepper_detector

        self.assertTrue(bool(black_pepper_detector.api_key), "ROBOFLOW_API_KEY must be configured")
        bp = black_pepper_detector.predict(str(ROOT / "test_pepper.jpg"))
        self.assertTrue(bp["success"])
        self.assertEqual(bp["status"], "pepper_detected")

        with tempfile.TemporaryDirectory() as reg_tmp:
            with _isolated_flask_storage(Path(reg_tmp)):
                client = app.app.test_client()
                with open(ROOT / "test_pepper.jpg", "rb") as fh:
                    r = client.post("/upload", data={"food_category": "black_pepper", "image": fh}, content_type="multipart/form-data")
                self.assertEqual(r.status_code, 200, "Flask /upload regression failed for black_pepper")


if __name__ == "__main__":
    unittest.main()
