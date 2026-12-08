import unittest
from datetime import date, timedelta
from decimal import Decimal

import pandas as pd

from src.ingestion.load_postgres import Measurement
from src.modeling.compare_models import (
    _permutation_importance,
    build_supervised_rows,
    split_rows,
)


class ModelComparisonDataTests(unittest.TestCase):
    def setUp(self):
        self.measurements = [
            Measurement(
                date=date(2026, 8, 1) + timedelta(days=day),
                barrage="Barrage A",
                capacite_mm3=Decimal("10"),
                reserve_mm3=Decimal("5"),
                taux_remplissage=Decimal(str(50 + day)),
            )
            for day in range(30)
        ]

    def test_features_use_only_observations_before_the_target_day(self):
        rows, reservoirs = build_supervised_rows(self.measurements, max_lag_days=7)

        first = rows[0]
        self.assertEqual(reservoirs, ["Barrage A"])
        self.assertEqual(first["date"], date(2026, 8, 8))
        self.assertEqual(first["lag_1"], 56)
        self.assertEqual(first["lag_oldest"], 50)
        self.assertEqual(first["mean_lookback"], 53)
        self.assertEqual(first["actual"], 57)

    def test_chronological_partitions_do_not_overlap(self):
        rows, _ = build_supervised_rows(self.measurements, max_lag_days=7)

        train, validation, test = split_rows(
            rows,
            validation_fraction=0.1,
            test_fraction=0.2,
        )

        self.assertLess(max(row["date"] for row in train), min(row["date"] for row in validation))
        self.assertLess(
            max(row["date"] for row in validation),
            min(row["date"] for row in test),
        )

    def test_persistence_explanation_ranks_previous_day_rate(self):
        features = pd.DataFrame(
            {
                "lag_1": [50.0, 52.0, 54.0, 56.0],
                "noise": [1.0, 1.0, 1.0, 1.0],
            }
        )
        targets = [51.0, 53.0, 55.0, 57.0]

        result = _permutation_importance(
            "persistence",
            None,
            features,
            targets,
            {"lag_1": "Taux précédent"},
            random_seed=42,
        )

        self.assertEqual(result["evaluation_split"], "validation")
        self.assertEqual(result["features"][0]["feature"], "lag_1")
        self.assertEqual(result["features"][0]["label"], "Taux précédent")
        self.assertGreater(result["features"][0]["mean_mae_increase_points"], 0)
        self.assertEqual(result["features"][1]["mean_mae_increase_points"], 0)


if __name__ == "__main__":
    unittest.main()
