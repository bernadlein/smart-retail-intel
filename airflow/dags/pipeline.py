
from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator

default_args = {"owner": "you", "retries": 0}

with DAG(
    dag_id="smart_retail_pipeline",
    start_date=datetime(2025, 1, 1),
    schedule_interval="@weekly",
    catchup=False,
    default_args=default_args,
) as dag:

    ingest = BashOperator(
        task_id="make_mock_data",
        bash_command="python -m src.data.make_mock_data",
    )

    train = BashOperator(
        task_id="train_baseline",
        bash_command="python -m src.models.train_baseline",
    )

    ingest >> train
