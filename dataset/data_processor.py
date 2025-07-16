import os
import glob
import pandas as pd

RAW_DATA_DIR = 'raw-data/set2'
PROCESSED_DATA_DIR = 'processed-data/set2'

os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

csv_files = glob.glob(os.path.join(RAW_DATA_DIR, '*-USD.csv'))

for file_path in csv_files:
    df = pd.read_csv(file_path, usecols=['Date','Open', 'High', 'Low', 'Close'])
    df = df.sort_values('Date', ascending=True)
    base_name = os.path.basename(file_path)
    processed_name = base_name.replace('.csv', '-processed.csv')
    processed_path = os.path.join(PROCESSED_DATA_DIR, processed_name)
    df.to_csv(processed_path, index=False)