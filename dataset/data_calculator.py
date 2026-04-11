import os
import glob
import pandas as pd
import mplfinance as mpf

RAW_DATA_DIR = 'raw-data/set2'
PROCESSED_DATA_DIR = 'calculated-data/set2'
PLOT_DIR = 'calculated-data/set2/plots'

os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

csv_files = glob.glob(os.path.join(RAW_DATA_DIR, '*-USD.csv'))

for file_path in csv_files:
    df = pd.read_csv(file_path, usecols=['Date','Open', 'High', 'Low', 'Close'])
    df = df.sort_values('Date', ascending=True)
    base_name = os.path.basename(file_path)
    processed_name = base_name.replace('.csv', '-calculated.csv')
    processed_path = os.path.join(PROCESSED_DATA_DIR, processed_name)

    # Calculate additional metrics (e.g., MACD, EMA, RSI)
    df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
    df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = df['EMA_12'] - df['EMA_26']
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['RSI'] = 100 - (100 / (1 + (df['Close'].diff().apply(lambda x: x if x > 0 else 0).rolling(window=14).mean() /
                                 df['Close'].diff().apply(lambda x: -x if x < 0 else 0).rolling(window=14).mean())))
    df['RSI'] = df['RSI'].fillna(0)  # Fill NaN values with 0 for RSI
    df['stock_d'] = df['Close'].pct_change() * 100
    df['stock_d'] = df['stock_d'].fillna(0)
    df['z_scored_macd'] = (df['MACD'] - df['MACD'].mean()) / df['MACD'].std()
    df['norm_rsi'] = df['RSI'] / 100
    df['norm_stock_d'] = ((df['stock_d'] - df['stock_d'].mean()) / df['stock_d'].std()) / 100
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)

    df = df[['Open', 'High', 'Low', 'Close', 'EMA_12', 'EMA_26', 'MACD', 'Signal_Line', 'RSI', 'norm_rsi', 'z_scored_macd', 'norm_stock_d']]
    df = df.dropna()
    df = df.reset_index()
    df['Date'] = df['Date'].dt.strftime('%Y-%m-%d')  # Format date for consistency

    # Save processed data
    df.to_csv(processed_path, index=False)

    # Prepare dataframe for candlestick plotting
    df_plot = df.copy()
    df_plot['Date'] = pd.to_datetime(df_plot['Date'])
    df_plot.set_index('Date', inplace=True)

    # Plot and save candlestick chart
    plot_name = os.path.basename(processed_path).replace('-calculated.csv', '-candlestick.png')
    plot_path = os.path.join(PLOT_DIR, plot_name)
    mpf.plot(df_plot, type='candle', style='charles', title=base_name, savefig=plot_path)