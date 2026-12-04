import csv
import json
import tempfile
import unittest
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import create_app


class PredictionApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.csv_path = self.root / "measurements.csv"
        self.params_path = self.root / "params.yaml"
        self.metrics_path = self.root / "metrics.json"
        self.model_dir = self.root / "models"
        self.model_dir.mkdir()

        with self.csv_path.open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "date",
                    "barrage",
                    "capacite_mm3",
                    "reserve_mm3",
                    "taux_remplissage",
                ],
            )
            writer.writeheader()
            for day in range(10):
                writer.writerow(
                    {
                        "date": (date(2026, 8, 1) + timedelta(days=day)).isoformat(),
                        "barrage": "Barrage A",
                        "capacite_mm3": Decimal("10"),
                        "reserve_mm3": Decimal("5"),
                        "taux_remplissage": Decimal(str(50 + day)),
                    }
                )
        self.params_path.write_text(
            "comparison:\n  max_lag_days: 7\n",
            encoding="utf-8",
        )
        self.metrics_path.write_text(
            json.dumps(
                {
                    "status": "experimental",
                    "selected_model_by_validation": "persistence",
                    "modeles": {
                        "persistence": {"validation_mae_points": 0.5}
                    },
                    "warnings": ["Historique expérimental"],
                }
            ),
            encoding="utf-8",
        )
        (self.model_dir / "persistence.json").write_text(
            json.dumps({"model_type": "persistence"}),
            encoding="utf-8",
        )
        self.client_context = TestClient(
            create_app(
                csv_path=self.csv_path,
                params_path=self.params_path,
                metrics_path=self.metrics_path,
                model_dir=self.model_dir,
            )
        )
        self.client = self.client_context.__enter__()

    def tearDown(self):
        self.client_context.__exit__(None, None, None)
        self.temp_dir.cleanup()

    def test_health_and_selected_model_are_available(self):
        health = self.client.get("/health")
        selected_model = self.client.get("/models/selected")

        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["selected_model"], "persistence")
        self.assertEqual(selected_model.json()["status"], "experimental")

    def test_prediction_uses_latest_rate_and_next_calendar_day(self):
        response = self.client.get("/predictions/Barrage%20A/next-day")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["forecast_date"], "2026-08-11")
        self.assertEqual(response.json()["predicted_fill_rate_pct"], 59.0)
        self.assertEqual(response.json()["model"], "persistence")

    def test_unknown_reservoir_returns_not_found(self):
        response = self.client.get("/predictions/Unknown/next-day")

        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
