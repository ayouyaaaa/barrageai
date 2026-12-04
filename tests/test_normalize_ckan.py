import sys
import tempfile
import unittest
from pathlib import Path

from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "ingestion"))
from normalize_ckan import normalize_workbook


class NormalizeWorkbookTests(unittest.TestCase):
    def test_normalizes_sheet_with_header_on_third_row(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "august.xlsx"
            workbook = Workbook()
            sheet = workbook.active
            sheet.title = "Août_2026"
            sheet.append(["Bassin", "Barrage A", "Barrage A"])
            sheet.append(["CAPACITÉ NORMALE (Mm³)", 20, 20])
            sheet.append(["JOUR", "RESERVE (Mm3)", "TAUX DE REMPLISSAGE (%)"])
            sheet.append([1, 10.5, 52.5])
            workbook.save(path)

            self.assertEqual(
                normalize_workbook(path),
                [
                    {
                        "date": "2026-08-01",
                        "barrage": "Barrage A",
                        "capacite_mm3": 20.0,
                        "reserve_mm3": 10.5,
                        "taux_remplissage": 52.5,
                    }
                ],
            )

    def test_normalizes_sheet_with_extra_rows_and_blank_duplicate_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "october.xlsx"
            workbook = Workbook()
            sheet = workbook.active
            sheet.title = "Oct_2026"
            sheet.append(["01/10/2026", "Barrage B", None])
            sheet.append([None, None, None])
            sheet.append(["CAPACITÉ NORMALE (Mm³)", 30, None])
            sheet.append(["JOUR", "RESERVE (Mm3)", "TAUX DE REMPLISSAGE (%)"])
            sheet.append([1, 18, 60])
            workbook.save(path)

            measurements = normalize_workbook(path)

            self.assertEqual(measurements[0]["date"], "2026-10-01")
            self.assertEqual(measurements[0]["barrage"], "Barrage B")
            self.assertEqual(measurements[0]["capacite_mm3"], 30.0)
            self.assertEqual(measurements[0]["reserve_mm3"], 18.0)
            self.assertEqual(measurements[0]["taux_remplissage"], 60.0)


if __name__ == "__main__":
    unittest.main()
