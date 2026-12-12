"""Integration tests for model training, Flask REST API, and SQLite persistence."""

from pathlib import Path
import sys
import tempfile
import unittest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "src"))

from train_model import train_and_save
from app import create_app


class TestReadmissionApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.metrics = train_and_save()

    def test_model_accuracy_threshold(self) -> None:
        self.assertGreaterEqual(self.metrics["accuracy"], 0.85)
        self.assertGreaterEqual(self.metrics["roc_auc"], 0.90)

    def test_api_predict_and_sqlite_logging(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(db_path=Path(tmpdir) / "test.db")
            client = app.test_client()

            health_res = client.get("/api/health")
            self.assertEqual(health_res.status_code, 200)
            self.assertTrue(health_res.get_json()["model_loaded"])

            payload = {
                "patient_name": "PAT-TEST",
                "age": 70,
                "length_of_stay": 8,
                "num_lab_procedures": 55,
                "num_medications": 18,
                "prior_inpatient_visits": 3,
                "prior_emergency_visits": 2,
                "comorbidity_score": 4,
                "admission_type": "Emergency",
                "discharge_disposition": "Skilled Nursing",
                "primary_diagnosis": "Cardiovascular",
            }
            pred_res = client.post("/api/predict", json=payload)
            self.assertEqual(pred_res.status_code, 201)
            body = pred_res.get_json()
            self.assertIn(body["risk_tier"], {"Low", "Moderate", "High"})

            hist_res = client.get("/api/predictions")
            self.assertEqual(hist_res.status_code, 200)
            self.assertEqual(len(hist_res.get_json()), 1)


if __name__ == "__main__":
    unittest.main()
