"""Test API dashboard. Bị bỏ qua nếu chưa sinh dữ liệu và mô hình."""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REQUIRED = [
    "data_preprocessed/test.csv",
    "models/edge_decision_tree_top8.joblib",
    "models/decision_tree.joblib",
    "models/random_forest.joblib",
    "models/xgboost.joblib",
]


@unittest.skipUnless(
    all(os.path.exists(os.path.join(ROOT, path)) for path in REQUIRED),
    "Cần chạy preprocess.py, evaluate_all.py và tune_and_prune.py trước",
)
class SimulateApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, os.path.join(ROOT, "application"))
        import app as dashboard

        cls.models = dashboard.models
        cls.client = dashboard.app.test_client()

    def test_every_model_classifies_samples(self):
        for model_id in self.models:
            with self.subTest(model=model_id):
                res = self.client.post("/api/simulate", json={"model_id": model_id, "sample_size": 25})
                data = res.get_json()
                self.assertEqual(res.status_code, 200)
                self.assertEqual(len(data["devices"]), 25)
                self.assertEqual(sum(data["category_counts"].values()), 25)
                self.assertEqual(
                    data["correct_samples"],
                    sum(d["device"] == d["actual"] for d in data["devices"]),
                )

    def test_threshold_controls_low_confidence_flag(self):
        data = self.client.post("/api/simulate", json={"threshold": 0}).get_json()
        self.assertEqual(data["low_confidence_alerts"], 0)

    def test_invalid_input_returns_400(self):
        bad_payloads = [
            [1],
            {"sample_size": "abc"},
            {"sample_size": None},
            {"sample_size": True},
            {"sample_size": 0},
            {"sample_size": 10**6},
            {"threshold": "x"},
            {"threshold": 2},
            {"model_id": "unknown"},
            {"model_id": [1]},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                res = self.client.post("/api/simulate", json=payload)
                self.assertEqual(res.status_code, 400)
                self.assertTrue(res.get_json()["message"])

    def test_malformed_body_returns_400(self):
        for kwargs in ({}, {"data": "{", "content_type": "application/json"},
                       {"data": '{"threshold": NaN}', "content_type": "application/json"}):
            with self.subTest(kwargs=kwargs):
                self.assertEqual(self.client.post("/api/simulate", **kwargs).status_code, 400)

    def test_pages_load(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(len(self.client.get("/api/models").get_json()), len(self.models))


if __name__ == "__main__":
    unittest.main()
