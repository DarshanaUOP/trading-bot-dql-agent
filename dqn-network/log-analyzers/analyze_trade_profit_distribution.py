import os
import pandas as pd
import matplotlib.pyplot as plt

# Directory containing CSV files
log_dir = './../logs'

# Read and combine all non-empty CSV files
dataframes = []
for file in os.listdir(log_dir):
    if file.endswith('.csv'):
        path = os.path.join(log_dir, file)
        df = pd.read_csv(path)
        if not df.empty and df.dropna(how='all', axis=1).shape[1] > 0:
            dataframes.append(df)

if not dataframes:
    raise ValueError("No valid non-empty CSV files found in the 'logs' directory.")

# Combine all data
combined_data = pd.concat(dataframes)

# Filter only SELL side
sell_data = combined_data[combined_data['side'] == 'SELL'].copy()

# Extract trade_profit values
sell_profit = sell_data['trade_profit']

# Plot histogram
plt.figure(figsize=(10, 5))
plt.hist(sell_profit, bins=50, color='green', alpha=0.75)
plt.title('Distribution of trade_profit for SELL')
plt.xlabel('trade_profit')
plt.ylabel('Frequency')
plt.grid(True)
plt.tight_layout()
plt.show()
