import pandas as pd

def load_data(filepath):
    df = pd.read_csv(filepath,skiprows=range(1, 15))
    df.fillna(0, inplace=True)
    return df
