import argparse
from html import parser
import pandas as pd
import mplfinance as mpf

def plot_candlestick_chart(assert_name):
    print(f"Plotting candlestick chart for {assert_name}...")
    df = pd.read_csv(f'set2/{assert_name}-USD-calculated.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    mpf.plot(df,
             type='candle',
             style='charles', title=assert_name,
             addplot=[
                 mpf.make_addplot(df['EMA_12'], color='blue', panel=0 , label='EMA 12'),
                 mpf.make_addplot(df['EMA_26'], color='red', panel=0 ,  label='EMA 26'),
                 mpf.make_addplot(df['MACD'], color='green', panel=1 , label='MACD'),
                 mpf.make_addplot(df['Signal_Line'], color='orange', panel=1 , label='Signal Line'),
                 mpf.make_addplot(df['RSI'], color='purple', panel=2 , label='RSI')
                ]
             )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Plot candlestick chart for a given assert name.')
    parser.add_argument('assert_name', type=str, help='The name of the assert to plot.')
    args = parser.parse_args()
    plot_candlestick_chart(args.assert_name)