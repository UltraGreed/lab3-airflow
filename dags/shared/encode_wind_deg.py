import numpy as np
import pandas as pd


def encode_wind_deg(df: pd.DataFrame):
    new_df = df.copy()
    rad = np.deg2rad(new_df['wind_deg'])
    new_df['wind_sin'] = np.sin(rad)
    new_df['wind_cos'] = np.cos(rad)
    return new_df.drop(['wind_deg'], axis=1)


