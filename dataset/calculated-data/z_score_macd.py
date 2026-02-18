import pandas as pd
import matplotlib.pyplot as plt

# Read the CSV file
df = pd.read_csv('set2/BTC-USD-calculated.csv') 

# Calculate Z-Score Normalization for MACD with window size 50
window_size = 50

# Assuming 'MACD' column exists; adjust column name if needed
if 'MACD' in df.columns:
    mean = df['MACD'].rolling(window=window_size).mean()
    std = df['MACD'].rolling(window=window_size).std()
    df['MACD_Z_Score'] = (df['MACD'] - mean) / std
    
    # Plot the results
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df['MACD'], label='MACD', alpha=0.7)
    plt.plot(df.index, df['MACD_Z_Score'], label='MACD Z-Score', alpha=0.7)
    plt.xlabel('Index')
    plt.ylabel('Value')
    plt.title('MACD and Z-Score Normalization')
    plt.legend()
    plt.grid(True)
    plt.show()
else:
    print("MACD column not found in the CSV file")