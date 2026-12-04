"""API locale de prédiction du taux de remplissage des barrages."""
import json
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Any

import joblib
import pandas as pd
import yaml
from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel

from src.ingestion.load_postgres import Measurement, read_measurements
from src.modeling.train_baseline import _group_complete_series

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = PROJECT_ROOT / "data" / "processed" / "barrages_journaliers.csv"
DEFAULT_PARAMS = PROJECT_ROOT / "params.yaml"
DEFAULT_METRICS = PROJECT_ROOT / "reports" / "model_comparison.json"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "comparison"
FEATURE_COLUMNS = ("lag_1", "lag_oldest", "mean_lookback", "delta_1")
MODEL_ARTIFACTS = {
    "persistence": "persistence.json",
    "ridge": "ridge.joblib",
    "random_forest": "random_forest.joblib",
    "flaml_automl": "flaml_automl.joblib",
}


class PredictionResponse(BaseModel):
    reservoir: str
    forecast_date: str
    predicted_fill_rate_pct: float
    model: str
    status: str
    warnings: list[str]


class PredictionService:
    def __init__(
        self,
        csv_path: Path,
        params_path: Path,
        metrics_path: Path,
        model_dir: Path,
    ) -> None:
        self.series = _group_complete_series(read_measurements(csv_path))
        report = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.status = report["status"]
        self.warnings = report.get("warnings", [])
        self.selected_model = report["selected_model_by_validation"]
        if self.selected_model not in MODEL_ARTIFACTS:
            raise ValueError(
                f"Modèle sélectionné non pris en charge : {self.selected_model}"
            )
        if self.selected_model not in report["modeles"]:
            raise ValueError(
                f"Métriques absentes pour le modèle {self.selected_model}"
            )
        self.validation_mae = report["modeles"][self.selected_model][
            "validation_mae_points"
        ]
        self.reservoir_names = sorted(self.series)
        with params_path.open(encoding="utf-8") as params_file:
            params = yaml.safe_load(params_file)
        self.max_lag_days = params["comparison"]["max_lag_days"]
        if type(self.max_lag_days) is not int or self.max_lag_days < 2:
            raise ValueError("comparison.max_lag_days doit être un entier >= 2")

        model_path = model_dir / MODEL_ARTIFACTS[self.selected_model]
        if self.selected_model == "persistence":
            model_definition = json.loads(model_path.read_text(encoding="utf-8"))
            if model_definition.get("model_type") != "persistence":
                raise ValueError(f"Artefact persistence invalide : {model_path}")
            self.model = None
        else:
            self.model = joblib.load(model_path)

    def predict(self, reservoir: str) -> tuple[str, float]:
        if reservoir not in self.series:
            raise KeyError(reservoir)
        observations: list[Measurement] = self.series[reservoir]
        if len(observations) < self.max_lag_days:
            raise ValueError(
                f"Historique insuffisant pour le barrage {reservoir}"
            )
        values = [float(item.taux_remplissage) for item in observations]
        latest = observations[-1]
        if self.selected_model == "persistence":
            predicted_rate = values[-1]
        else:
            previous_rates = values[-self.max_lag_days:]
            record: dict[str, Any] = {
                "lag_1": values[-1],
                "lag_oldest": values[-self.max_lag_days],
                "mean_lookback": sum(previous_rates) / len(previous_rates),
                "delta_1": values[-1] - values[-2],
            }
            record.update(
                {
                    f"barrage_{index}": int(name == reservoir)
                    for index, name in enumerate(self.reservoir_names)
                }
            )
            feature_columns = [
                *FEATURE_COLUMNS,
                *(f"barrage_{index}" for index in range(len(self.reservoir_names))),
            ]
            features = pd.DataFrame([record], columns=feature_columns)
            predicted_rate = float(self.model.predict(features)[0])

        if not 0 <= predicted_rate <= 100:
            raise ValueError(
                f"Le modèle a produit un taux hors de [0, 100] : {predicted_rate}"
            )
        return (latest.date + timedelta(days=1)).isoformat(), predicted_rate


def create_app(
    csv_path: Path = DEFAULT_CSV,
    params_path: Path = DEFAULT_PARAMS,
    metrics_path: Path = DEFAULT_METRICS,
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> FastAPI:
    app = FastAPI(
        title="BarrageAI Prediction API",
        description=(
            "Prévision expérimentale à un jour du taux de remplissage "
            "des barrages marocains."
        ),
        version="0.1.0",
    )
    app.state.prediction_service = None

    def get_service(request: Request) -> PredictionService:
        service = request.app.state.prediction_service
        if service is None:
            try:
                service = PredictionService(
                    csv_path,
                    params_path,
                    metrics_path,
                    model_dir,
                )
            except (OSError, ValueError, KeyError, TypeError, EOFError, ImportError) as error:
                raise HTTPException(
                    status_code=503,
                    detail=f"Modèle de prédiction indisponible : {error}",
                ) from error
            request.app.state.prediction_service = service
        return service

    service_dependency = Annotated[PredictionService, Depends(get_service)]

    @app.get("/health")
    def health(service: service_dependency) -> dict[str, str]:
        return {"status": "ready", "selected_model": service.selected_model}

    @app.get("/reservoirs")
    def reservoirs(service: service_dependency) -> dict[str, list[str]]:
        return {"reservoirs": service.reservoir_names}

    @app.get("/models/selected")
    def selected_model(service: service_dependency) -> dict[str, Any]:
        return {
            "model": service.selected_model,
            "status": service.status,
            "validation_mae_points": service.validation_mae,
            "warnings": service.warnings,
        }

    @app.get(
        "/predictions/{reservoir}/next-day",
        response_model=PredictionResponse,
    )
    def predict_next_day(
        reservoir: str,
        service: service_dependency,
    ) -> PredictionResponse:
        try:
            forecast_date, predicted_rate = service.predict(reservoir)
        except KeyError:
            raise HTTPException(
                status_code=404,
                detail=f"Barrage inconnu : {reservoir}",
            ) from None
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return PredictionResponse(
            reservoir=reservoir,
            forecast_date=forecast_date,
            predicted_fill_rate_pct=round(predicted_rate, 6),
            model=service.selected_model,
            status=service.status,
            warnings=service.warnings,
        )

    return app


app = create_app()
