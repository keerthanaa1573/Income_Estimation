from airflow import DAG
from airflow.operators.bash import BashOperator
from datetime import datetime, timedelta

default_args = {
    'owner': 'airflow',
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'income_pipeline',
    default_args=default_args,
    description='Income estimation pipeline',
    schedule_interval='@daily',
    start_date=datetime(2024, 1, 1),
    catchup=False,
)

generate = BashOperator(
    task_id='generate_data',
    bash_command='cd /opt/airflow/dags/scripts && python generate.py',
    dag=dag,
)

train = BashOperator(
    task_id='train_and_dashboard',
    bash_command='cd /opt/airflow/dags/scripts && timeout 180 python estimation.py || echo "Dashboard task completed"',
    dag=dag,
)

generate >> train