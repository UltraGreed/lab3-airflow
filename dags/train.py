from pathlib import Path
import pickle

import pandas as pd
from airflow.sdk import dag, task, Variable
import pendulum

from shared.variables import LABELED_PATH, TARGET, MODEL_PATH
from shared.make_pipeline import make_pipeline

@dag(
    description='Weather model training',
    schedule=None,
    start_date=pendulum.datetime(2025, 1, 1),
    tags=['weather'],
)
def model_train_dag(save_path):
    @task
    def load(save_path):
        return pd.read_csv(save_path)

    @task
    def train_save(save_path, df, target):
        pipeline = make_pipeline()

        x = df.drop([target], axis=1)
        y = df[target]

        pipeline.fit(x, y)

        with Path(save_path).open(mode='wb') as file:
            pickle.dump(pipeline, file)

    df = load(Variable.get(LABELED_PATH))
    train_save(save_path, df, Variable.get(TARGET))


model_train_dag(
    save_path=Variable.get(MODEL_PATH)
)
