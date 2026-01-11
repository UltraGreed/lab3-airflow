import pandas as pd


PATH_IN = 'lab5/saved/weather.csv'
PATH_OUT = 'lab5/saved/labeled.csv'
OPTIMAL_WEATHER = 'Clear'
OPTIMAL_TEMP = 25
RANGE_TEMP = 10
OPTIMAL_HUM = 60
RANGE_HUM = 60
OPTIMAL_WIND = 15
RANGE_WIND = 15


def goodness(data):
    """Return a value representing how good is weather in range from 0 to 100."""
    _, weather, _, temp_feels_like, _, _, _, humidity, wind_speed, _, _, _ = data

    value = 25 if weather == OPTIMAL_WEATHER else 0
    value += 25 * max(0, (1 - abs(OPTIMAL_TEMP - temp_feels_like) / RANGE_TEMP))
    value += 25 * max(0, (1 - abs(OPTIMAL_HUM - humidity) / RANGE_HUM))
    value += 25 * max(0, (1 - abs(OPTIMAL_WIND - wind_speed) / RANGE_WIND))

    return value


def fill_train(path_in, path_out):
    df = pd.read_csv(path_in)
    df = df.drop(['goodness'], axis=1, errors='ignore')
    df['goodness'] = df.apply(goodness, axis=1)
    df.to_csv(path_out, index=False)


if __name__ == '__main__':
    fill_train(PATH_IN, PATH_OUT)
