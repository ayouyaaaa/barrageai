import sys
import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "ingestion"))
from load_postgres import Measurement
from validate_dataset import build_quality_report


class QualityReportTests(unittest.TestCase):
    def test_short_complete_history_warns_without_failing(self):
        measurements = [
            Measurement(
                date=date(2026, 8, day),
                barrage="Barrage A",
                capacite_mm3=Decimal("20"),
                reserve_mm3=Decimal("10"),
                taux_remplissage=Decimal("50"),
            )
            for day in (1, 2)
        ]

        report = build_quality_report(measurements)

        self.assertEqual(report["status"], "passed_with_warnings")
        self.assertEqual(report["jours_manquants_total"], 0)
        self.assertEqual(len(report["warnings"]), 1)

    def test_missing_day_fails_the_quality_gate(self):
        measurements = [
            Measurement(
                date=date(2026, 8, day),
                barrage="Barrage A",
                capacite_mm3=Decimal("20"),
                reserve_mm3=Decimal("10"),
                taux_remplissage=Decimal("50"),
            )
            for day in (1, 3)
        ]

        report = build_quality_report(measurements)

        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["jours_manquants_total"], 1)

    def test_rate_inconsistent_with_reserve_and_capacity_fails(self):
        measurement = Measurement(
            date=date(2026, 8, 1),
            barrage="Barrage A",
            capacite_mm3=Decimal("20"),
            reserve_mm3=Decimal("10"),
            taux_remplissage=Decimal("51"),
        )

        report = build_quality_report([measurement])

        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["ecart_taux_max_points"], 1.0)


if __name__ == "__main__":
    unittest.main()
