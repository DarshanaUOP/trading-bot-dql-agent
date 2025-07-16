import os
import glob
import pandas as pd
import mplfinance as mpf

RAW_DATA_DIR = 'raw-data/set2'
PROCESSED_DATA_DIR = 'processed-data/set2'
PLOT_DIR = 'processed-data/set2/plots'

os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

csv_files = glob.glob(os.path.join(RAW_DATA_DIR, '*-USD.csv'))

for file_path in csv_files:
    df = pd.read_csv(file_path, usecols=['Date','Open', 'High', 'Low', 'Close'])
    df = df.sort_values('Date', ascending=True)
    base_name = os.path.basename(file_path)
    processed_name = base_name.replace('.csv', '-processed.csv')
    processed_path = os.path.join(PROCESSED_DATA_DIR, processed_name)
    df.to_csv(processed_path, index=False)

    # Prepare dataframe for candlestick plotting
    df_plot = df.copy()
    df_plot['Date'] = pd.to_datetime(df_plot['Date'])
    df_plot.set_index('Date', inplace=True)

    # Plot and save candlestick chart
    plot_name = os.path.basename(processed_path).replace('-processed.csv', '-candlestick.png')
    plot_path = os.path.join(PLOT_DIR, plot_name)
    mpf.plot(df_plot, type='candle', style='charles', title=base_name, savefig=plot_path)