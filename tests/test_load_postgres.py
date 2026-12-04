import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "ingestion"))
from load_postgres import read_measurements


class ReadMeasurementsTests(unittest.TestCase):
    def write_csv(self, directory, fill_rate):
        path = Path(directory) / "measurements.csv"
        with path.open("w", encoding="utf-8", newline="") as csv_file:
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
            writer.writerow(
                {
                    "date": "2026-08-01",
                    "barrage": "Barrage A",
                    "capacite_mm3": "20",
                    "reserve_mm3": "10.5",
                    "taux_remplissage": str(fill_rate),
                }
            )
        return path

    def test_reads_csv_as_typed_measurements(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_csv(directory, "52.5")

            measurements = read_measurements(path)

            self.assertEqual(len(measurements), 1)
            self.assertEqual(measurements[0].barrage, "Barrage A")
            self.assertEqual(str(measurements[0].capacite_mm3), "20")
            self.assertEqual(str(measurements[0].reserve_mm3), "10.5")

    def test_rejects_fill_rate_outside_database_constraint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_csv(directory, "101")

            with self.assertRaisesRegex(ValueError, "hors de"):
                read_measurements(path)


if __name__ == "__main__":
    unittest.main()
