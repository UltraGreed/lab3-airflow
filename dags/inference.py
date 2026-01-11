import pickle
from pathlib import Path

import pandas as pd
from airflow.sdk import dag, task, Variable
import pendulum

from shared.encode_wind_deg import encode_wind_deg  # noqa
from shared.variables import MODEL_PATH, DATA_PATH, INFERENCE_PATH


@dag(
    description='Weather model inference',
    schedule=None,
    start_date=pendulum.datetime(2025, 1, 1),
    tags=['weather'],
)
def model_inference_dag(save_path):
    @task
    def load_data(data_path):
        return pd.read_csv(data_path).iloc[[-1]]

    @task
    def inference(model_path, data):
        with Path(model_path).open(mode='rb') as file:
            model = pickle.load(file)  # noqa
        return model.predict(data).tolist()

    @task
    def save(result_path, result, data):
        df = pd.DataFrame(data={'id': data['id'], 'goodness': result})
        write_header = not Path(result_path).exists()
        df.to_csv(result_path, index=False, header=write_header, mode='a')

    data = load_data(Variable.get(DATA_PATH))
    result = inference(Variable.get(MODEL_PATH), data)
    save(save_path, result, data)


model_inference_dag(
    save_path=Variable.get(INFERENCE_PATH)
)
