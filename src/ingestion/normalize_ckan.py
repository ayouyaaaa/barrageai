"""Normalise les classeurs journaliers CKAN en un CSV par barrage et par date.

Usage :
    python -m src.ingestion.normalize_ckan
    python -m src.ingestion.normalize_ckan --input-dir data/raw --output data/processed/barrages.csv
"""
import argparse
import csv
import math
import re
import unicodedata
from datetime import date, datetime
from pathlib import Path

from openpyxl import load_workbook

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "barrages_journaliers.csv"
OUTPUT_COLUMNS = [
    "date",
    "barrage",
    "capacite_mm3",
    "reserve_mm3",
    "taux_remplissage",
]
MONTHS = {
    "janv": 1,
    "janvier": 1,
    "fevr": 2,
    "fevrier": 2,
    "mars": 3,
    "avril": 4,
    "mai": 5,
    "juin": 6,
    "juil": 7,
    "juillet": 7,
    "aout": 8,
    "sept": 9,
    "septembre": 9,
    "oct": 10,
    "octobre": 10,
    "nov": 11,
    "novembre": 11,
    "dec": 12,
    "decembre": 12,
}


def _normalized_text(value: object) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    return text.encode("ascii", "ignore").decode("ascii").strip().lower()


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() in {"", "-", "—"}
    return isinstance(value, float) and math.isnan(value)


def _number(value: object, context: str) -> float | None:
    if _is_missing(value):
        return None
    text = str(value).strip().replace("\u00a0", "").replace(" ", "")
    text = text.replace("%", "").replace(",", ".")
    try:
        result = float(text)
    except ValueError:
        raise ValueError(f"{context}: valeur numérique invalide {value!r}") from None
    if not math.isfinite(result):
        raise ValueError(f"{context}: valeur numérique non finie {value!r}")
    return result


def _try_number(value: object) -> float | None:
    if _is_missing(value):
        return None
    try:
        return _number(value, "cellule")
    except ValueError:
        return None


def _month_year(sheet_name: str) -> tuple[int, int]:
    normalized = _normalized_text(sheet_name)
    match = re.search(r"([a-z]+)[_\s-]+(20\d{2})", normalized)
    if not match or match.group(1) not in MONTHS:
        raise ValueError(
            f"Feuille {sheet_name!r}: mois/année introuvables dans son nom"
        )
    return MONTHS[match.group(1)], int(match.group(2))


def _cell(rows: list[tuple], row_index: int, column: int) -> object:
    if row_index >= len(rows) or column >= len(rows[row_index]):
        return None
    return rows[row_index][column]


def _find_header_row(rows: list[tuple]) -> int | None:
    for row_index, row in enumerate(rows):
        if row and _normalized_text(row[0]) == "jour":
            return row_index
    return None


def _barrage_name(rows: list[tuple], header_row: int, columns: tuple[int, int]) -> str:
    excluded = {"bassin", "capacite normale", "reserve", "taux de remplissage", "jour"}
    candidates = []
    for row_index in range(header_row):
        for column in columns:
            value = _cell(rows, row_index, column)
            if not isinstance(value, str) or _is_missing(value):
                continue
            name = value.strip()
            if _normalized_text(name) in excluded or _try_number(value) is not None:
                continue
            candidates.append(name)
    if not candidates:
        raise ValueError(f"Colonnes {columns}: nom de barrage introuvable")
    return candidates[-1]


def _capacity(rows: list[tuple], header_row: int, columns: tuple[int, int]) -> float | None:
    for row_index in range(header_row):
        label = _normalized_text(_cell(rows, row_index, 0))
        if "capacite normale" not in label:
            continue
        for column in columns:
            value = _try_number(_cell(rows, row_index, column))
            if value is not None:
                return value
    return None


def _row_date(value: object, month: int, year: int, context: str) -> date | None:
    if _is_missing(value):
        return None
    if isinstance(value, (datetime, date)):
        return value.date() if isinstance(value, datetime) else value
    try:
        day_number = float(str(value).strip().replace(",", "."))
    except ValueError:
        return None
    if not day_number.is_integer() or not 1 <= day_number <= 31:
        raise ValueError(f"{context}: jour invalide {value!r}")
    try:
        return date(year, month, int(day_number))
    except ValueError as error:
        raise ValueError(f"{context}: date invalide ({error})") from None


def normalize_workbook(path: Path) -> list[dict[str, object]]:
    """Extract daily reservoir measurements from supported workbook sheets."""
    measurements = []
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet in workbook.worksheets:
            rows = list(sheet.iter_rows(values_only=True))
            if not rows or len(rows[0]) < 3:
                continue
            header_row = _find_header_row(rows)
            if header_row is None:
                continue
            month, year = _month_year(sheet.title)
            reservoirs = []
            for reserve_column in range(1, len(rows[header_row]) - 1, 2):
                fill_column = reserve_column + 1
                reserve_label = _normalized_text(_cell(rows, header_row, reserve_column))
                fill_label = _normalized_text(_cell(rows, header_row, fill_column))
                if "reserve" not in reserve_label or "taux" not in fill_label:
                    continue
                columns = (reserve_column, fill_column)
                reservoirs.append(
                    (
                        columns,
                        _barrage_name(rows, header_row, columns),
                        _capacity(rows, header_row, columns),
                    )
                )
            if not reservoirs:
                raise ValueError(
                    f"{path.name}, feuille {sheet.title!r}: aucun barrage détecté"
                )

            for row_index in range(header_row + 1, len(rows)):
                context = f"{path.name}, feuille {sheet.title!r}, ligne {row_index + 1}"
                measurement_date = _row_date(
                    _cell(rows, row_index, 0), month, year, context
                )
                if measurement_date is None:
                    continue
                for (reserve_column, fill_column), name, capacity in reservoirs:
                    reserve = _number(_cell(rows, row_index, reserve_column), context)
                    fill_rate = _number(_cell(rows, row_index, fill_column), context)
                    if reserve is None and fill_rate is None:
                        continue
                    measurements.append(
                        {
                            "date": measurement_date.isoformat(),
                            "barrage": name,
                            "capacite_mm3": capacity,
                            "reserve_mm3": reserve,
                            "taux_remplissage": fill_rate,
                        }
                    )
    finally:
        workbook.close()
    return measurements


def normalize_directory(input_dir: Path, output_path: Path) -> int:
    workbooks = sorted(input_dir.glob("*.xlsx"))
    if not workbooks:
        raise FileNotFoundError(f"Aucun classeur .xlsx trouvé dans {input_dir}")

    unique_measurements: dict[tuple[str, str], dict[str, object]] = {}
    for workbook in workbooks:
        measurements = normalize_workbook(workbook)
        if not measurements:
            print(f"Ignoré (aucune feuille de mesures journalières) : {workbook.name}")
            continue
        for measurement in measurements:
            key = (str(measurement["date"]), str(measurement["barrage"]))
            previous = unique_measurements.get(key)
            if previous is not None and previous != measurement:
                raise ValueError(
                    f"Mesures contradictoires pour {key[1]} le {key[0]}"
                )
            unique_measurements[key] = measurement

    if not unique_measurements:
        raise ValueError(f"Aucune mesure journalière exploitable dans {input_dir}")

    records = sorted(
        unique_measurements.values(),
        key=lambda item: (str(item["date"]), str(item["barrage"])),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(records)
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    count = normalize_directory(args.input_dir, args.output)
    print(f"{count} mesure(s) écrite(s) dans {args.output}")


if __name__ == "__main__":
    main()
