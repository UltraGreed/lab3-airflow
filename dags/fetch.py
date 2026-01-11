from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
import requests

from airflow.sdk import dag, task, Variable, chain
import pandas as pd
import pendulum
from pathlib import Path

from shared.variables import API_KEY, API_URL, DATA_PATH, COUNTER_PATH, CITY


def kelvin_to_celsius(kelvins):
    return kelvins - 273.15


def get_api_url(city, key):
    return f'{Variable.get(API_URL)}q={city}&appid={key}'

def make_api_call(url, timeout=3):
    return requests.get(url, timeout=timeout)


@dag(
    description='OpenWeatherAPI fetching',
    schedule='0/10 * * * *',
    start_date=pendulum.datetime(2025, 1, 1),
    tags=['weather'],
)
def openweathermap_fetch_dag(city, save_path):
    @task(multiple_outputs=True)
    def fetch(city: str):
        key = Variable.get(API_KEY)
        url = get_api_url(city, key)

        return make_api_call(url).json()

    @task
    def process(data: dict):
        data['weather'] = data['weather'][0]

        df = pd.json_normalize(data)
        selected_cols = {
            'weather.main': 'weather',
            'main.temp': 'temp',
            'main.feels_like': 'temp_feels_like',
            'main.temp_min': 'temp_min',
            'main.temp_max': 'temp_max',
            'main.pressure': 'pressure',
            'main.humidity': 'humidity',
            'wind.speed': 'wind_speed',
            'wind.deg': 'wind_deg',
            'wind.gust': 'wind_gust',
            'name': 'city',
        }

        df = df[selected_cols.keys()]

        df = df.rename(columns=selected_cols)  # type: ignore

        temp_cols = 'temp', 'temp_feels_like', 'temp_min', 'temp_max'
        for col in temp_cols:
            df[col] = kelvin_to_celsius(df[col])

        return df

    @task.short_circuit
    def branch_duplicate(data_path, df):
        return not (pd.read_csv(data_path).drop(['id'], axis=1).iloc[-1] == df.iloc[0]).all()

    @task
    def save(data_path: str, df: pd.DataFrame):
        ctr_path = Variable.get(COUNTER_PATH)
        ctr = int(Path(ctr_path).read_text()) if Path(ctr_path).exists() else 0

        df.insert(0, 'id', ctr)

        write_header = not Path(data_path).exists()

        df.to_csv(data_path, index=False, mode='a', header=write_header)

        Path(ctr_path).write_text(str(ctr + 1))

    @task
    def trigger_inference():
        TriggerDagRunOperator(
            task_id='trigger_task',
            trigger_dag_id="model_inference_dag",
        ).execute({})


    data = fetch(city)

    df = process(data)  # type: ignore

    chain(branch_duplicate(save_path, df), save(save_path, df), trigger_inference())  # type: ignore


openweathermap_fetch_dag(
    city=Variable.get(CITY),
    save_path=Variable.get(DATA_PATH),
)
