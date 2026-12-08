import csv
import json
import tempfile
import unittest
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import create_app, require_access_token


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
                    "explainability": {
                        "method": "permutation_importance",
                        "evaluation_split": "validation",
                        "selected_model": "persistence",
                        "features": [
                            {
                                "feature": "lag_1",
                                "label": "Taux précédent",
                                "mean_mae_increase_points": 0.2,
                                "std_mae_increase_points": 0.1,
                            }
                        ],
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
        app = create_app(
            csv_path=self.csv_path,
            params_path=self.params_path,
            metrics_path=self.metrics_path,
            model_dir=self.model_dir,
        )
        app.dependency_overrides[require_access_token] = lambda: {"sub": "test-user"}
        self.client_context = TestClient(app)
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

    def test_model_explainability_returns_validation_feature_importance(self):
        response = self.client.get("/models/explainability")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["evaluation_split"],
            "validation",
        )
        self.assertEqual(response.json()["features"][0]["feature"], "lag_1")

    def test_model_explainability_requires_a_generated_report(self):
        report = json.loads(self.metrics_path.read_text(encoding="utf-8"))
        report.pop("explainability")
        self.metrics_path.write_text(json.dumps(report), encoding="utf-8")

        with TestClient(
            create_app(
                csv_path=self.csv_path,
                params_path=self.params_path,
                metrics_path=self.metrics_path,
                model_dir=self.model_dir,
            )
        ) as legacy_client:
            legacy_client.app.dependency_overrides[require_access_token] = (
                lambda: {"sub": "test-user"}
            )
            response = legacy_client.get("/models/explainability")

        self.assertEqual(response.status_code, 503)

    def test_protected_route_rejects_missing_or_malformed_bearer_token(self):
        with TestClient(
            create_app(
                csv_path=self.csv_path,
                params_path=self.params_path,
                metrics_path=self.metrics_path,
                model_dir=self.model_dir,
            )
        ) as unauthenticated_client:
            health = unauthenticated_client.get("/health")
            missing_token = unauthenticated_client.get("/reservoirs")
            malformed_token = unauthenticated_client.get(
                "/reservoirs",
                headers={"Authorization": "Bearer not-a-jwt"},
            )

        self.assertEqual(health.status_code, 200)
        self.assertEqual(missing_token.status_code, 401)
        self.assertEqual(malformed_token.status_code, 401)


if __name__ == "__main__":
    unittest.main()
