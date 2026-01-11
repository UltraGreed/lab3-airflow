import logging

import pendulum
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error
from airflow.sdk import dag, task, Variable

from shared.variables import LABELED_PATH, INFERENCE_PATH, TARGET, PLOT_PATH


logger = logging.getLogger(__name__)


@dag(
    description='Weather model plotting',
    schedule=None,
    start_date=pendulum.datetime(2025, 1, 1),
    tags=['weather'],
)
def model_plot_dag(save_path):
    @task
    def load_true(labeled_path, target):
        return pd.read_csv(labeled_path)[['id', target]]

    @task
    def load_predict(inference_path, target):
        return pd.read_csv(inference_path)[['id', target]]

    @task
    def plot(save_path, df_true, df_predict, target):
        plt.plot(df_true['id'], df_true[target], label='True goodness')
        plt.plot(df_predict['id'], df_predict[target], label='Predict goodness')
        plt.legend()
        plt.savefig(save_path)
        plt.close()

        mask = df_true['id'].isin(df_predict['id']) & df_predict['id'].isin(df_true['id'])
        df_true = df_true[mask]
        df_predict = df_predict[mask]

        logger.info("MSE: %f", mean_squared_error(df_true[target], df_predict[target]))
        logger.info("R2: %f", r2_score(df_true[target], df_predict[target]))

    target = Variable.get(TARGET)
    df_true = load_true(Variable.get(LABELED_PATH), target)
    df_predict = load_predict(Variable.get(INFERENCE_PATH), target)
    plot(save_path, df_true, df_predict, target)


model_plot_dag(
    save_path=Variable.get(PLOT_PATH)
)
