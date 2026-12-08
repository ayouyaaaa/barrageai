"""API locale de prédiction du taux de remplissage des barrages."""
import json
import os
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Any, TypeAlias

import joblib
import jwt
import pandas as pd
import yaml
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import OAuth2AuthorizationCodeBearer
from pydantic import BaseModel
from jwt.exceptions import (
    PyJWKClientConnectionError,
    PyJWKClientError,
    PyJWTError,
)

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
KEYCLOAK_ISSUER = os.getenv(
    "KEYCLOAK_ISSUER",
    "http://127.0.0.1:8082/realms/barrageai",
)
KEYCLOAK_JWKS_URL = os.getenv(
    "KEYCLOAK_JWKS_URL",
    f"{KEYCLOAK_ISSUER}/protocol/openid-connect/certs",
)
KEYCLOAK_AUTHORIZATION_URL = os.getenv(
    "KEYCLOAK_AUTHORIZATION_URL",
    f"{KEYCLOAK_ISSUER}/protocol/openid-connect/auth",
)
KEYCLOAK_TOKEN_URL = os.getenv(
    "KEYCLOAK_TOKEN_URL",
    f"{KEYCLOAK_ISSUER}/protocol/openid-connect/token",
)
KEYCLOAK_AUDIENCE = os.getenv("KEYCLOAK_AUDIENCE", "barrageai-api")
KEYCLOAK_SWAGGER_CLIENT_ID = os.getenv(
    "KEYCLOAK_SWAGGER_CLIENT_ID",
    "barrageai-swagger",
)
oauth2_scheme = OAuth2AuthorizationCodeBearer(
    authorizationUrl=KEYCLOAK_AUTHORIZATION_URL,
    tokenUrl=KEYCLOAK_TOKEN_URL,
    scheme_name="KeycloakOAuth2",
)
jwks_client = jwt.PyJWKClient(KEYCLOAK_JWKS_URL, timeout=5)


def require_access_token(token: Annotated[str, Depends(oauth2_scheme)]) -> dict[str, Any]:
    try:
        signing_key = jwks_client.get_signing_key_from_jwt(token).key
        return jwt.decode(
            token,
            signing_key,
            algorithms=["RS256"],
            audience=KEYCLOAK_AUDIENCE,
            issuer=KEYCLOAK_ISSUER,
            options={"require": ["exp", "iat", "sub", "aud", "iss"]},
        )
    except PyJWKClientConnectionError as error:
        raise HTTPException(
            status_code=503,
            detail="Service d'authentification indisponible",
        ) from error
    except (PyJWKClientError, PyJWTError) as error:
        raise HTTPException(
            status_code=401,
            detail="Jeton invalide ou expiré",
            headers={"WWW-Authenticate": "Bearer"},
        ) from error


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
        explainability = report.get("explainability")
        if explainability is not None and not isinstance(explainability, dict):
            raise ValueError("Rapport d'explicabilité invalide")
        self.explainability: dict[str, Any] | None = explainability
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
        swagger_ui_init_oauth={
            "clientId": KEYCLOAK_SWAGGER_CLIENT_ID,
            "usePkceWithAuthorizationCodeGrant": True,
        },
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

    ServiceDependency: TypeAlias = Annotated[
        PredictionService,
        Depends(get_service),
    ]

    @app.get("/health")
    def health(service: ServiceDependency) -> dict[str, str]:
        return {"status": "ready", "selected_model": service.selected_model}

    @app.get(
        "/reservoirs",
        dependencies=[Depends(require_access_token)],
    )
    def reservoirs(service: ServiceDependency) -> dict[str, list[str]]:
        return {"reservoirs": service.reservoir_names}

    @app.get(
        "/models/selected",
        dependencies=[Depends(require_access_token)],
    )
    def selected_model(service: ServiceDependency) -> dict[str, Any]:
        return {
            "model": service.selected_model,
            "status": service.status,
            "validation_mae_points": service.validation_mae,
            "warnings": service.warnings,
        }

    @app.get(
        "/models/explainability",
        dependencies=[Depends(require_access_token)],
    )
    def model_explainability(service: ServiceDependency) -> dict[str, Any]:
        if service.explainability is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Explicabilité indisponible : relancez "
                    "src.modeling.compare_models."
                ),
            )
        return service.explainability

    @app.get(
        "/predictions/{reservoir}/next-day",
        response_model=PredictionResponse,
        dependencies=[Depends(require_access_token)],
    )
    def predict_next_day(
        reservoir: str,
        service: ServiceDependency,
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
