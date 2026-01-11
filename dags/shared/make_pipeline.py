from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder, RobustScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import ElasticNetCV

from shared.encode_wind_deg import encode_wind_deg

def make_pipeline():
    cat_columns = ['weather', 'city']
    num_columns = ['temp', 'temp_feels_like', 'temp_min', 'temp_max',
                   'pressure', 'humidity', 'wind_speed', 'wind_gust']

    encode_cat = ColumnTransformer([
        ('cat', TargetEncoder(), cat_columns),
        ('num', 'passthrough', num_columns),
    ], remainder='drop', verbose_feature_names_out=False)

    return Pipeline([
        ('encode_wind_deg', FunctionTransformer(encode_wind_deg)),
        ('encode_cat', encode_cat),
        ('scale', RobustScaler()),
        ('model', ElasticNetCV(l1_ratio=[.1, .5, .7, .9, .95, .99, 1], max_iter=10_000))
    ])
