"""Valide le CSV des mesures et produit un rapport de qualité.

Usage :
    python -m src.ingestion.validate_dataset
    python -m src.ingestion.validate_dataset --csv data/processed/barrages_journaliers.csv
"""
import argparse
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from src.ingestion.load_postgres import Measurement, read_measurements

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = PROJECT_ROOT / "data" / "processed" / "barrages_journaliers.csv"
DEFAULT_REPORT = PROJECT_ROOT / "data" / "processed" / "quality_report.json"
RATE_TOLERANCE = Decimal("0.1")
MIN_HISTORY_DAYS = 365


def build_quality_report(measurements: list[Measurement]) -> dict[str, object]:
    if not measurements:
        raise ValueError("Aucune mesure à valider")

    by_barrage: dict[str, list[Measurement]] = defaultdict(list)
    errors = []
    warnings = []
    missing_capacity = 0
    missing_reserve = 0
    missing_fill_rate = 0
    rate_errors = []

    for measurement in measurements:
        by_barrage[measurement.barrage].append(measurement)
        if measurement.capacite_mm3 is None:
            missing_capacity += 1
        elif measurement.capacite_mm3 <= 0:
            errors.append(f"{measurement.barrage} le {measurement.date}: capacité non positive")
        if measurement.reserve_mm3 is None:
            missing_reserve += 1
        if measurement.taux_remplissage is None:
            missing_fill_rate += 1
        if (
            measurement.capacite_mm3 is not None
            and measurement.capacite_mm3 > 0
            and measurement.reserve_mm3 is not None
            and measurement.taux_remplissage is not None
        ):
            expected_rate = (
                measurement.reserve_mm3 / measurement.capacite_mm3 * Decimal("100")
            )
            rate_errors.append(abs(expected_rate - measurement.taux_remplissage))

    if missing_capacity:
        errors.append(f"{missing_capacity} mesure(s) sans capacité")
    if missing_reserve:
        errors.append(f"{missing_reserve} mesure(s) sans réserve")
    if missing_fill_rate:
        errors.append(f"{missing_fill_rate} mesure(s) sans taux de remplissage")

    series = []
    total_missing_days = 0
    for barrage, entries in sorted(by_barrage.items()):
        dates = {entry.date for entry in entries}
        start = min(dates)
        end = max(dates)
        calendar_days = (end - start).days + 1
        missing_days = calendar_days - len(dates)
        total_missing_days += missing_days
        if missing_days:
            errors.append(f"{barrage}: {missing_days} jour(s) manquant(s) dans la série")
        series.append(
            {
                "barrage": barrage,
                "mesures": len(entries),
                "debut": start.isoformat(),
                "fin": end.isoformat(),
                "jours_manquants": missing_days,
            }
        )

    start_date = min(entry.date for entry in measurements)
    end_date = max(entry.date for entry in measurements)
    history_days = (end_date - start_date).days + 1
    if history_days < MIN_HISTORY_DAYS:
        warnings.append(
            f"Historique de {history_days} jours seulement; "
            f"{MIN_HISTORY_DAYS} jours minimum recommandés pour évaluer un modèle."
        )

    max_rate_error = max(rate_errors, default=Decimal("0"))
    if max_rate_error > RATE_TOLERANCE:
        errors.append(
            f"Écart taux calculé/source maximal {max_rate_error:.4f} point(s), "
            f"tolérance {RATE_TOLERANCE}."
        )

    status = "failed" if errors else "passed_with_warnings" if warnings else "passed"
    return {
        "status": status,
        "source": "Data.gov.ma",
        "mesures": len(measurements),
        "barrages": len(by_barrage),
        "debut": start_date.isoformat(),
        "fin": end_date.isoformat(),
        "jours_historique": history_days,
        "valeurs_manquantes": {
            "capacite": missing_capacity,
            "reserve": missing_reserve,
            "taux_remplissage": missing_fill_rate,
        },
        "jours_manquants_total": total_missing_days,
        "ecart_taux_max_points": round(float(max_rate_error), 6),
        "series": series,
        "errors": errors,
        "warnings": warnings,
    }


def validate_csv(csv_path: Path, report_path: Path) -> dict[str, object]:
    report = build_quality_report(read_measurements(csv_path))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    report = validate_csv(args.csv, args.report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Rapport écrit dans {args.report}")
    if report["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
