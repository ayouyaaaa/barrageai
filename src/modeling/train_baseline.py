"""Compare des prévisions de persistance sur un horizon journalier."""
import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from statistics import mean
from typing import Any

import yaml

from src.ingestion.load_postgres import Measurement, read_measurements

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = PROJECT_ROOT / "data" / "processed" / "barrages_journaliers.csv"
DEFAULT_PARAMS = PROJECT_ROOT / "params.yaml"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "baseline.json"
DEFAULT_METRICS = PROJECT_ROOT / "reports" / "baseline_metrics.json"
DEFAULT_PREDICTIONS = PROJECT_ROOT / "reports" / "test_predictions.csv"


def _read_parameters(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as params_file:
        params = yaml.safe_load(params_file)
    if not isinstance(params, dict) or not isinstance(params.get("baseline"), dict):
        raise ValueError(f"Paramètres baseline absents ou invalides dans {path}")
    baseline = params["baseline"]
    windows = baseline.get("window_candidates")
    if (
        not isinstance(windows, list)
        or not windows
        or any(type(window) is not int or window < 1 for window in windows)
    ):
        raise ValueError("baseline.window_candidates doit contenir des entiers positifs")
    if len(set(windows)) != len(windows):
        raise ValueError("baseline.window_candidates ne doit pas contenir de doublons")

    validation_fraction = baseline.get("validation_fraction")
    test_fraction = baseline.get("test_fraction")
    fractions = (validation_fraction, test_fraction)
    if any(
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not 0 < value < 1
        for value in fractions
    ):
        raise ValueError("Les fractions de validation et de test doivent être dans ]0, 1[")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("Les fractions de validation et de test doivent totaliser moins de 1")

    minimum_history_days = baseline.get("minimum_history_days")
    if type(minimum_history_days) is not int or minimum_history_days < 1:
        raise ValueError("baseline.minimum_history_days doit être un entier positif")
    return baseline


def _group_complete_series(
    measurements: list[Measurement],
) -> dict[str, list[Measurement]]:
    grouped: dict[str, list[Measurement]] = defaultdict(list)
    for measurement in measurements:
        if measurement.taux_remplissage is None:
            raise ValueError(
                f"Taux de remplissage manquant pour {measurement.barrage} "
                f"le {measurement.date}"
            )
        grouped[measurement.barrage].append(measurement)

    for barrage, entries in grouped.items():
        entries.sort(key=lambda entry: entry.date)
        for previous, current in zip(entries, entries[1:]):
            if current.date - previous.date != timedelta(days=1):
                raise ValueError(
                    f"{barrage}: dates non consécutives entre "
                    f"{previous.date} et {current.date}"
                )
    return dict(grouped)


def evaluate_baseline(
    measurements: list[Measurement],
    parameters: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    series = _group_complete_series(measurements)
    if not series:
        raise ValueError("Aucune mesure à évaluer")

    windows = parameters["window_candidates"]
    validation_fraction = float(parameters["validation_fraction"])
    test_fraction = float(parameters["test_fraction"])
    minimum_history_days = parameters["minimum_history_days"]
    predictions: list[dict[str, Any]] = []
    selected_windows = {}
    per_reservoir_metrics = {}
    forecast_values = {}
    latest_observations = {}

    for barrage, entries in sorted(series.items()):
        values = [float(entry.taux_remplissage) for entry in entries]
        count = len(entries)
        validation_start = int(count * (1 - validation_fraction - test_fraction))
        test_start = int(count * (1 - test_fraction))
        if validation_start < max(windows) or test_start <= validation_start:
            raise ValueError(
                f"{barrage}: historique trop court pour les fenêtres et les partitions "
                "demandées"
            )

        validation_mae = {
            window: mean(
                abs(values[index] - mean(values[index - window:index]))
                for index in range(validation_start, test_start)
            )
            for window in windows
        }
        selected_window = min(windows, key=validation_mae.__getitem__)
        selected_windows[barrage] = selected_window

        reservoir_predictions = []
        for index in range(test_start, count):
            prediction = mean(values[index - selected_window:index])
            reservoir_predictions.append(
                {
                    "date": entries[index].date.isoformat(),
                    "barrage": barrage,
                    "actual_taux_remplissage": values[index],
                    "predicted_taux_remplissage": prediction,
                    "window_days": selected_window,
                }
            )
        predictions.extend(reservoir_predictions)
        test_mae = mean(
            abs(
                row["actual_taux_remplissage"]
                - row["predicted_taux_remplissage"]
            )
            for row in reservoir_predictions
        )
        per_reservoir_metrics[barrage] = {
            "mae_points": round(test_mae, 6),
            "test_observations": len(reservoir_predictions),
            "selected_window_days": selected_window,
        }

        latest = entries[-1]
        latest_observations[barrage] = {
            "date": latest.date.isoformat(),
            "taux_remplissage": values[-1],
        }
        forecast_values[barrage] = mean(values[-selected_window:])

    overall_mae = mean(
        abs(row["actual_taux_remplissage"] - row["predicted_taux_remplissage"])
        for row in predictions
    )
    start_date = min(entry.date for entry in measurements)
    end_date = max(entry.date for entry in measurements)
    history_days = (end_date - start_date).days + 1
    warnings = []
    if history_days < minimum_history_days:
        warnings.append(
            f"Historique de {history_days} jours seulement; "
            f"{minimum_history_days} jours minimum recommandés."
        )

    metrics = {
        "status": "experimental" if warnings else "evaluated",
        "target": "taux_remplissage",
        "horizon_days": 1,
        "mae_points": round(overall_mae, 6),
        "test_observations": len(predictions),
        "data": {
            "mesures": len(measurements),
            "barrages": len(series),
            "debut": start_date.isoformat(),
            "fin": end_date.isoformat(),
            "jours_historique": history_days,
        },
        "barrages_details": per_reservoir_metrics,
        "warnings": warnings,
    }
    model = {
        "model_type": "moving_average_baseline",
        "target": "taux_remplissage",
        "horizon_days": 1,
        "selected_windows_days": selected_windows,
        "last_observations": latest_observations,
        "next_day_forecasts": forecast_values,
    }
    return metrics, model, predictions


def train(
    csv_path: Path,
    params_path: Path,
    model_path: Path,
    metrics_path: Path,
    predictions_path: Path,
) -> dict[str, Any]:
    parameters = _read_parameters(params_path)
    metrics, model, predictions = evaluate_baseline(
        read_measurements(csv_path), parameters
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(
        json.dumps(model, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with predictions_path.open("w", encoding="utf-8", newline="") as output_file:
        fieldnames = [
            "date",
            "barrage",
            "actual_taux_remplissage",
            "predicted_taux_remplissage",
            "window_days",
        ]
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(predictions)
    _log_to_mlflow(
        parameters,
        metrics,
        model,
        model_path,
        metrics_path,
        predictions_path,
    )
    return metrics


def _log_to_mlflow(
    parameters: dict[str, Any],
    metrics: dict[str, Any],
    model: dict[str, Any],
    model_path: Path,
    metrics_path: Path,
    predictions_path: Path,
) -> None:
    import mlflow
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}",
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("BarrageAI - taux de remplissage")
    with mlflow.start_run(run_name="moving-average-baseline-1day"):
        mlflow.log_params(
            {
                "window_candidates": ",".join(
                    str(window) for window in parameters["window_candidates"]
                ),
                "validation_fraction": parameters["validation_fraction"],
                "test_fraction": parameters["test_fraction"],
                "minimum_history_days": parameters["minimum_history_days"],
            }
        )
        mlflow.log_metrics(
            {
                "mae_points": metrics["mae_points"],
                "test_observations": metrics["test_observations"],
                "history_days": metrics["data"]["jours_historique"],
            }
        )
        mlflow.set_tags(
            {
                "model_type": model["model_type"],
                "status": metrics["status"],
                "horizon_days": str(model["horizon_days"]),
            }
        )
        for artifact in (model_path, metrics_path, predictions_path):
            mlflow.log_artifact(str(artifact))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    args = parser.parse_args()
    metrics = train(
        args.csv,
        args.params,
        args.model,
        args.metrics,
        args.predictions,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
