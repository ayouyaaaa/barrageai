"""Compare quatre modèles de prévision sur un découpage chronologique commun."""
import argparse
import csv
import json
import os
import random
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import joblib
import mlflow
import pandas as pd
import yaml
from dotenv import load_dotenv
from flaml import AutoML
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.ingestion.load_postgres import Measurement, read_measurements
from src.modeling.train_baseline import _group_complete_series, _read_parameters

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = PROJECT_ROOT / "data" / "processed" / "barrages_journaliers.csv"
DEFAULT_PARAMS = PROJECT_ROOT / "params.yaml"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "comparison"
DEFAULT_METRICS = PROJECT_ROOT / "reports" / "model_comparison.json"
DEFAULT_PREDICTIONS = PROJECT_ROOT / "reports" / "model_comparison_predictions.csv"
NUMERIC_FEATURES = ("lag_1", "lag_oldest", "mean_lookback", "delta_1")
PERMUTATION_REPEATS = 5
FEATURE_LABELS = {
    "lag_1": "Taux de remplissage du jour précédent",
    "lag_oldest": "Taux de remplissage au début de la fenêtre",
    "mean_lookback": "Moyenne du taux sur la fenêtre historique",
    "delta_1": "Variation du taux depuis le jour précédent",
}


def build_supervised_rows(
    measurements: list[Measurement],
    max_lag_days: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    if max_lag_days < 2:
        raise ValueError("max_lag_days doit être supérieur ou égal à 2")
    series = _group_complete_series(measurements)
    if not series:
        raise ValueError("Aucune mesure à entraîner")

    rows = []
    for barrage, entries in sorted(series.items()):
        rates = [float(entry.taux_remplissage) for entry in entries]
        for index in range(max_lag_days, len(entries)):
            previous_rates = rates[index - max_lag_days:index]
            rows.append(
                {
                    "date": entries[index].date,
                    "barrage": barrage,
                    "lag_1": rates[index - 1],
                    "lag_oldest": rates[index - max_lag_days],
                    "mean_lookback": mean(previous_rates),
                    "delta_1": rates[index - 1] - rates[index - 2],
                    "actual": rates[index],
                }
            )
    if not rows:
        raise ValueError("Historique insuffisant pour créer les variables retardées")
    return rows, sorted(series)


def split_rows(
    rows: list[dict[str, Any]],
    validation_fraction: float,
    test_fraction: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    dates = sorted({row["date"] for row in rows})
    train_end = int(len(dates) * (1 - validation_fraction - test_fraction))
    validation_end = int(len(dates) * (1 - test_fraction))
    if train_end < 1 or validation_end <= train_end or validation_end >= len(dates):
        raise ValueError("Historique insuffisant pour le découpage train/validation/test")

    train_dates = set(dates[:train_end])
    validation_dates = set(dates[train_end:validation_end])
    test_dates = set(dates[validation_end:])
    partitions = (
        [row for row in rows if row["date"] in train_dates],
        [row for row in rows if row["date"] in validation_dates],
        [row for row in rows if row["date"] in test_dates],
    )
    if any(not partition for partition in partitions):
        raise ValueError("Chaque partition doit contenir au moins une observation")
    return partitions


def _features_frame(
    rows: list[dict[str, Any]],
    reservoir_names: list[str],
) -> pd.DataFrame:
    reservoir_columns = {
        name: f"barrage_{index}" for index, name in enumerate(reservoir_names)
    }
    records = []
    for row in rows:
        record = {feature: row[feature] for feature in NUMERIC_FEATURES}
        record.update(
            {
                column: int(row["barrage"] == name)
                for name, column in reservoir_columns.items()
            }
        )
        records.append(record)
    return pd.DataFrame(records)


def _permutation_importance(
    model_name: str,
    model: Any,
    features: pd.DataFrame,
    targets: list[float],
    feature_labels: dict[str, str],
    random_seed: int,
) -> dict[str, Any]:
    def predict(values: pd.DataFrame) -> Any:
        if model_name == "persistence":
            return values["lag_1"].to_list()
        return model.predict(values)

    baseline_mae = float(mean_absolute_error(targets, predict(features)))
    generator = random.Random(random_seed)
    feature_results = []
    for feature in features.columns:
        values = features[feature].to_list()
        permuted_maes = []
        for _ in range(PERMUTATION_REPEATS):
            indices = list(range(len(values)))
            generator.shuffle(indices)
            permuted_features = features.copy()
            permuted_features[feature] = [values[index] for index in indices]
            permuted_maes.append(
                float(mean_absolute_error(targets, predict(permuted_features)))
            )
        mae_increases = [score - baseline_mae for score in permuted_maes]
        feature_results.append(
            {
                "feature": feature,
                "label": feature_labels.get(feature, feature),
                "mean_mae_increase_points": round(mean(mae_increases), 6),
                "std_mae_increase_points": round(pstdev(mae_increases), 6),
            }
        )
    feature_results.sort(
        key=lambda result: (-result["mean_mae_increase_points"], result["feature"])
    )
    return {
        "method": "permutation_importance",
        "evaluation_split": "validation",
        "scoring": "mean_absolute_error",
        "selected_model": model_name,
        "baseline_mae_points": round(baseline_mae, 6),
        "permutation_repeats": PERMUTATION_REPEATS,
        "interpretation": (
            "Une hausse positive indique que la permutation augmente l'erreur "
            "de validation. Cette importance mesure une association prédictive, "
            "pas un effet causal."
        ),
        "features": feature_results,
    }


def _parameters(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    with path.open(encoding="utf-8") as params_file:
        config = yaml.safe_load(params_file)
    if not isinstance(config, dict) or not isinstance(config.get("comparison"), dict):
        raise ValueError(f"Paramètres comparison absents ou invalides dans {path}")
    baseline = _read_parameters(path)
    comparison = config["comparison"]
    max_lag_days = comparison.get("max_lag_days")
    budget = comparison.get("automl_time_budget_seconds")
    seed = comparison.get("random_seed")
    if type(max_lag_days) is not int or max_lag_days < 2:
        raise ValueError("comparison.max_lag_days doit être un entier >= 2")
    if type(budget) is not int or budget < 1:
        raise ValueError("comparison.automl_time_budget_seconds doit être positif")
    if type(seed) is not int:
        raise ValueError("comparison.random_seed doit être un entier")
    return baseline, comparison


def compare_models(
    measurements: list[Measurement],
    baseline_parameters: dict[str, Any],
    comparison_parameters: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    max_lag_days = comparison_parameters["max_lag_days"]
    rows, reservoir_names = build_supervised_rows(measurements, max_lag_days)
    train_rows, validation_rows, test_rows = split_rows(
        rows,
        float(baseline_parameters["validation_fraction"]),
        float(baseline_parameters["test_fraction"]),
    )

    x_train = _features_frame(train_rows, reservoir_names)
    x_validation = _features_frame(validation_rows, reservoir_names)
    x_test = _features_frame(test_rows, reservoir_names)
    y_train = pd.Series([row["actual"] for row in train_rows], dtype="float64")
    y_validation = [row["actual"] for row in validation_rows]
    y_test = [row["actual"] for row in test_rows]

    seed = comparison_parameters["random_seed"]
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(x_train, y_train)
    forest = RandomForestRegressor(
        n_estimators=200,
        max_depth=5,
        min_samples_leaf=3,
        random_state=seed,
        n_jobs=1,
    )
    forest.fit(x_train, y_train)

    automl = AutoML()
    automl.fit(
        X_train=x_train,
        y_train=y_train,
        task="regression",
        metric="mae",
        time_budget=comparison_parameters["automl_time_budget_seconds"],
        eval_method="holdout",
        split_type="time",
        estimator_list=["rf", "extra_tree"],
        n_jobs=1,
        seed=seed,
        verbose=0,
    )

    models = {
        "persistence": None,
        "ridge": ridge,
        "random_forest": forest,
        "flaml_automl": automl,
    }
    model_paths = {
        "persistence": "persistence.json",
        "ridge": "ridge.joblib",
        "random_forest": "random_forest.joblib",
        "flaml_automl": "flaml_automl.joblib",
    }
    model_predictions = {}
    validation_scores = {}
    test_scores = {}
    for name, model in models.items():
        validation_prediction = (
            [row["lag_1"] for row in validation_rows]
            if model is None
            else model.predict(x_validation)
        )
        test_prediction = (
            [row["lag_1"] for row in test_rows]
            if model is None
            else model.predict(x_test)
        )
        validation_scores[name] = float(
            mean_absolute_error(y_validation, validation_prediction)
        )
        test_scores[name] = float(mean_absolute_error(y_test, test_prediction))
        model_predictions[name] = test_prediction

    selected_model = min(validation_scores, key=validation_scores.__getitem__)
    reservoir_feature_labels = {
        f"barrage_{index}": f"Barrage : {name}"
        for index, name in enumerate(reservoir_names)
    }
    explainability = _permutation_importance(
        selected_model,
        models[selected_model],
        x_validation,
        y_validation,
        {**FEATURE_LABELS, **reservoir_feature_labels},
        seed,
    )
    start_date = min(entry.date for entry in measurements)
    end_date = max(entry.date for entry in measurements)
    history_days = (end_date - start_date).days + 1
    warnings = []
    if history_days < baseline_parameters["minimum_history_days"]:
        warnings.append(
            f"Historique de {history_days} jours seulement; "
            f"{baseline_parameters['minimum_history_days']} jours minimum recommandés."
        )

    report = {
        "status": "experimental" if warnings else "evaluated",
        "target": "taux_remplissage",
        "horizon_days": 1,
        "selected_model_by_validation": selected_model,
        "explainability": explainability,
        "data": {
            "mesures": len(measurements),
            "barrages": len(reservoir_names),
            "debut": start_date.isoformat(),
            "fin": end_date.isoformat(),
            "jours_historique": history_days,
        },
        "split": {
            "entrainement": len(train_rows),
            "validation": len(validation_rows),
            "test": len(test_rows),
            "debut_test": min(row["date"] for row in test_rows).isoformat(),
            "fin_test": max(row["date"] for row in test_rows).isoformat(),
        },
        "modeles": {
            name: {
                "validation_mae_points": round(validation_scores[name], 6),
                "test_mae_points": round(test_scores[name], 6),
                "test_observations": len(test_rows),
                "artefact": model_paths[name],
            }
            for name in models
        },
        "warnings": warnings,
    }

    predictions = []
    for model_name, values in model_predictions.items():
        for row, prediction in zip(test_rows, values):
            predictions.append(
                {
                    "date": row["date"].isoformat(),
                    "barrage": row["barrage"],
                    "modele": model_name,
                    "actual_taux_remplissage": row["actual"],
                    "predicted_taux_remplissage": float(prediction),
                }
            )
    artifacts = {
        "models": models,
        "model_paths": model_paths,
        "selected_model": selected_model,
        "automl_best_estimator": automl.best_estimator,
        "automl_best_config": automl.best_config,
    }
    return report, predictions, artifacts


def _log_runs(
    report: dict[str, Any],
    model_dir: Path,
    metrics_path: Path,
    predictions_path: Path,
    baseline_parameters: dict[str, Any],
    comparison_parameters: dict[str, Any],
    artifacts: dict[str, Any],
) -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}",
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("BarrageAI - taux de remplissage")
    for name, result in report["modeles"].items():
        with mlflow.start_run(run_name=f"{name.replace('_', '-')}-1day"):
            mlflow.log_params(
                {
                    "model_family": name,
                    "horizon_days": 1,
                    "max_lag_days": comparison_parameters["max_lag_days"],
                    "validation_fraction": baseline_parameters["validation_fraction"],
                    "test_fraction": baseline_parameters["test_fraction"],
                    "random_seed": comparison_parameters["random_seed"],
                }
            )
            mlflow.log_metrics(
                {
                    "validation_mae_points": result["validation_mae_points"],
                    "mae_points": result["test_mae_points"],
                    "test_observations": result["test_observations"],
                    "history_days": report["data"]["jours_historique"],
                }
            )
            mlflow.set_tags(
                {
                    "status": report["status"],
                    "selected_by_validation": str(
                        name == report["selected_model_by_validation"]
                    ).lower(),
                }
            )
            if name == "flaml_automl":
                mlflow.log_param(
                    "automl_best_estimator", artifacts["automl_best_estimator"]
                )
                mlflow.log_param(
                    "automl_best_config",
                    json.dumps(artifacts["automl_best_config"], sort_keys=True),
                )
            mlflow.log_artifact(str(model_dir / result["artefact"]), artifact_path="model")
            mlflow.log_artifact(str(metrics_path), artifact_path="reports")
            mlflow.log_artifact(str(predictions_path), artifact_path="reports")


def train_comparison(
    csv_path: Path,
    params_path: Path,
    model_dir: Path,
    metrics_path: Path,
    predictions_path: Path,
) -> dict[str, Any]:
    baseline_parameters, comparison_parameters = _parameters(params_path)
    report, predictions, artifacts = compare_models(
        read_measurements(csv_path),
        baseline_parameters,
        comparison_parameters,
    )
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)

    persistence_model = {
        "model_type": "persistence",
        "target": "taux_remplissage",
        "horizon_days": 1,
        "features": ["lag_1"],
    }
    (model_dir / "persistence.json").write_text(
        json.dumps(persistence_model, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for name, model in artifacts["models"].items():
        if model is not None:
            joblib.dump(model, model_dir / artifacts["model_paths"][name])

    metrics_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with predictions_path.open("w", encoding="utf-8", newline="") as output_file:
        fieldnames = [
            "date",
            "barrage",
            "modele",
            "actual_taux_remplissage",
            "predicted_taux_remplissage",
        ]
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(predictions)
    _log_runs(
        report,
        model_dir,
        metrics_path,
        predictions_path,
        baseline_parameters,
        comparison_parameters,
        artifacts,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    args = parser.parse_args()
    report = train_comparison(
        args.csv,
        args.params,
        args.model_dir,
        args.metrics,
        args.predictions,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
