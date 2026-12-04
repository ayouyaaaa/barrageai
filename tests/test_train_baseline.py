import unittest
from datetime import date, timedelta
from decimal import Decimal

from src.ingestion.load_postgres import Measurement
from src.modeling.train_baseline import evaluate_baseline


class BaselineEvaluationTests(unittest.TestCase):
    def test_constant_series_has_zero_error_and_experimental_status(self):
        measurements = [
            Measurement(
                date=date(2026, 8, 1) + timedelta(days=day),
                barrage="Barrage A",
                capacite_mm3=Decimal("10"),
                reserve_mm3=Decimal("5"),
                taux_remplissage=Decimal("50"),
            )
            for day in range(20)
        ]
        parameters = {
            "window_candidates": [1, 3],
            "validation_fraction": 0.2,
            "test_fraction": 0.2,
            "minimum_history_days": 365,
        }

        metrics, model, predictions = evaluate_baseline(measurements, parameters)

        self.assertEqual(metrics["status"], "experimental")
        self.assertEqual(metrics["mae_points"], 0)
        self.assertEqual(model["selected_windows_days"]["Barrage A"], 1)
        self.assertEqual(model["next_day_forecasts"]["Barrage A"], 50)
        self.assertEqual(len(predictions), 4)

    def test_rejects_gaps_in_reservoir_history(self):
        measurements = [
            Measurement(
                date=date(2026, 8, day),
                barrage="Barrage A",
                capacite_mm3=Decimal("10"),
                reserve_mm3=Decimal("5"),
                taux_remplissage=Decimal("50"),
            )
            for day in (1, 3)
        ]

        with self.assertRaisesRegex(ValueError, "dates non consécutives"):
            evaluate_baseline(
                measurements,
                {
                    "window_candidates": [1],
                    "validation_fraction": 0.25,
                    "test_fraction": 0.25,
                    "minimum_history_days": 365,
                },
            )


if __name__ == "__main__":
    unittest.main()
