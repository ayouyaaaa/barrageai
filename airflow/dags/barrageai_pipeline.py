"""Airflow orchestration for the BarrageAI data and model pipeline."""
from datetime import datetime, timedelta, timezone

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT_DIR = "/opt/airflow/project"

with DAG(
    dag_id="barrageai_training_pipeline",
    description="Normalize, validate and train BarrageAI models",
    start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "barrageai",
        "retries": 1,
        "retry_delay": timedelta(minutes=5),
    },
    tags=["barrageai", "tp07"],
) as dag:
    normalize = BashOperator(
        task_id="normalize_ckan_data",
        bash_command="python -m src.ingestion.normalize_ckan",
        cwd=PROJECT_DIR,
    )
    validate = BashOperator(
        task_id="validate_dataset",
        bash_command="python -m src.ingestion.validate_dataset",
        cwd=PROJECT_DIR,
    )
    train_baseline = BashOperator(
        task_id="train_baseline",
        bash_command="python -m src.modeling.train_baseline",
        cwd=PROJECT_DIR,
    )
    compare_models = BashOperator(
        task_id="compare_models",
        bash_command="python -m src.modeling.compare_models",
        cwd=PROJECT_DIR,
    )

    normalize >> validate >> train_baseline >> compare_models
