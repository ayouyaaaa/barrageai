"""Charge le CSV normalisé dans les tables barrages et mesures de PostgreSQL.

Usage :
    python -m src.ingestion.load_postgres
    python -m src.ingestion.load_postgres --csv data/processed/barrages_journaliers.csv
"""
import argparse
import csv
import os
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

import psycopg2
from dotenv import load_dotenv
from psycopg2.extras import execute_values

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = PROJECT_ROOT / "data" / "processed" / "barrages_journaliers.csv"
REQUIRED_COLUMNS = {
    "date",
    "barrage",
    "capacite_mm3",
    "reserve_mm3",
    "taux_remplissage",
}


@dataclass(frozen=True)
class Measurement:
    date: date
    barrage: str
    capacite_mm3: Decimal | None
    reserve_mm3: Decimal | None
    taux_remplissage: Decimal | None


def _decimal(value: str | None, context: str) -> Decimal | None:
    if value is None or not value.strip():
        return None
    try:
        number = Decimal(value.strip().replace(",", "."))
    except InvalidOperation:
        raise ValueError(f"{context}: valeur numérique invalide {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{context}: valeur numérique non finie {value!r}")
    return number


def read_measurements(csv_path: Path) -> list[Measurement]:
    measurements = []
    seen = set()
    with csv_path.open(encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV vide ou sans en-tête : {csv_path}")
        missing_columns = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing_columns:
            raise ValueError(
                f"Colonnes manquantes dans {csv_path} : "
                f"{', '.join(sorted(missing_columns))}"
            )

        for line_number, row in enumerate(reader, start=2):
            context = f"{csv_path}, ligne {line_number}"
            barrage = (row["barrage"] or "").strip()
            if not barrage:
                raise ValueError(f"{context}: nom de barrage vide")
            try:
                measurement_date = date.fromisoformat(row["date"])
            except (TypeError, ValueError):
                raise ValueError(f"{context}: date ISO invalide {row['date']!r}") from None
            capacity = _decimal(row["capacite_mm3"], context)
            reserve = _decimal(row["reserve_mm3"], context)
            fill_rate = _decimal(row["taux_remplissage"], context)
            if fill_rate is not None and not Decimal("0") <= fill_rate <= Decimal("100"):
                raise ValueError(f"{context}: taux de remplissage hors de [0, 100]")

            key = (barrage, measurement_date)
            if key in seen:
                raise ValueError(
                    f"{context}: mesure en double pour {barrage} le {measurement_date}"
                )
            seen.add(key)
            measurements.append(
                Measurement(
                    date=measurement_date,
                    barrage=barrage,
                    capacite_mm3=capacity,
                    reserve_mm3=reserve,
                    taux_remplissage=fill_rate,
                )
            )

    if not measurements:
        raise ValueError(f"Aucune mesure à importer depuis {csv_path}")
    return measurements


def load_measurements(
    measurements: list[Measurement], connection: psycopg2.extensions.connection
) -> int:
    capacities = {}
    for measurement in measurements:
        if measurement.capacite_mm3 is not None:
            capacities[measurement.barrage] = measurement.capacite_mm3

    with connection:
        with connection.cursor() as cursor:
            barrage_ids = {}
            for name in sorted({measurement.barrage for measurement in measurements}):
                cursor.execute(
                    """
                    INSERT INTO barrages (nom, capacite_mm3)
                    VALUES (%s, %s)
                    ON CONFLICT (nom) DO UPDATE
                    SET capacite_mm3 = COALESCE(
                        EXCLUDED.capacite_mm3, barrages.capacite_mm3
                    )
                    RETURNING id
                    """,
                    (name, capacities.get(name)),
                )
                barrage_ids[name] = cursor.fetchone()[0]

            values = [
                (
                    barrage_ids[measurement.barrage],
                    measurement.date,
                    measurement.reserve_mm3,
                    measurement.taux_remplissage,
                )
                for measurement in measurements
            ]
            execute_values(
                cursor,
                """
                INSERT INTO mesures (barrage_id, date, reserve_mm3, taux_remplissage)
                VALUES %s
                ON CONFLICT (barrage_id, date) DO UPDATE
                SET reserve_mm3 = EXCLUDED.reserve_mm3,
                    taux_remplissage = EXCLUDED.taux_remplissage
                """,
                values,
                page_size=500,
            )
    return len(measurements)


def _connection_options() -> dict[str, str | int]:
    load_dotenv(PROJECT_ROOT / ".env")
    user = os.getenv("POSTGRES_USER")
    password = os.getenv("POSTGRES_PASSWORD")
    if not user or not password:
        raise RuntimeError(
            "POSTGRES_USER et POSTGRES_PASSWORD doivent être définis dans .env"
        )
    return {
        "host": os.getenv("POSTGRES_HOST", "localhost"),
        "port": int(os.getenv("POSTGRES_PORT", "5432")),
        "dbname": os.getenv("POSTGRES_DB", "barrageai"),
        "user": user,
        "password": password,
        "connect_timeout": 10,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()
    measurements = read_measurements(args.csv)
    try:
        options = _connection_options()
    except RuntimeError as error:
        parser.error(str(error))
    connection = psycopg2.connect(**options)
    try:
        count = load_measurements(measurements, connection)
    finally:
        connection.close()
    print(f"{count} mesure(s) chargée(s) dans PostgreSQL.")


if __name__ == "__main__":
    main()
