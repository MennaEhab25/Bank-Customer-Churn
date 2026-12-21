"""Smoke tests for validation, prediction, batch handling, and the API.

Run from the project root:
    python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "src"))

from predict import predict, validate  # noqa: E402


class TestPrediction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = pd.read_csv(BASE / "data" / "sample_input.csv")

    def test_valid_sample_predicts_all_tasks(self):
        self.assertEqual(validate(self.sample), [])
        out = predict(self.sample)
        self.assertEqual(len(out), len(self.sample))
        for column in ("predicted_balance", "churn_probability", "churn_label", "cluster"):
            self.assertIn(column, out.columns)
        self.assertTrue(out["churn_probability"].between(0, 1).all())
        self.assertTrue((out["predicted_balance"] >= 0).all())

    def test_reordered_and_extra_columns_are_handled(self):
        shuffled = self.sample[list(reversed(self.sample.columns))].copy()
        shuffled["Exited"] = 0
        shuffled["CustomerId"] = range(len(shuffled))
        self.assertEqual(validate(shuffled), [])
        self.assertEqual(len(predict(shuffled)), len(shuffled))

    def test_missing_values_are_imputed_by_saved_pipeline(self):
        frame = self.sample.copy()
        frame.loc[0, "Balance"] = None
        frame.loc[1, "Geography"] = None
        self.assertEqual(validate(frame), [])
        self.assertEqual(len(predict(frame)), len(frame))

    def test_bad_sample_returns_clear_errors(self):
        bad = pd.read_csv(BASE / "data" / "sample_input_bad.csv")
        errors = validate(bad)
        self.assertTrue(any("Italy" in error for error in errors))
        self.assertTrue(any("Age" in error for error in errors))

    def test_non_numeric_text_is_not_a_crash(self):
        frame = self.sample.astype(object)
        frame.loc[0, "Age"] = "not-a-number"
        errors = validate(frame)
        self.assertTrue(any("Age must be numeric" in error for error in errors))

    def test_missing_column_and_unknown_category(self):
        self.assertTrue(validate(self.sample.drop(columns=["Age"])))
        frame = self.sample.copy()
        frame.loc[0, "Geography"] = "Italy"
        self.assertTrue(any("Unknown Geography" in e for e in validate(frame)))

    def test_api_health_prediction_and_error(self):
        from fastapi.testclient import TestClient
        from api import app

        client = TestClient(app)
        self.assertEqual(client.get("/").json(), {"status": "ok"})
        good = {
            "CreditScore": 650, "Geography": "France", "Gender": "Male",
            "Age": 40, "Tenure": 5, "Balance": 50000.0, "NumOfProducts": 1,
            "HasCrCard": 1, "IsActiveMember": 1, "EstimatedSalary": 100000.0,
        }
        response = client.post("/predict", json=good)
        self.assertEqual(response.status_code, 200)
        self.assertIn("churn_probability", response.json())
        bad = dict(good, Geography="Italy")
        self.assertEqual(client.post("/predict", json=bad).status_code, 400)


if __name__ == "__main__":
    unittest.main()
