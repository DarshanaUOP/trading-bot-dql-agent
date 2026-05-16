import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog


def select_log_directory():
    root = tk.Tk()
    root.withdraw()
    root.wm_attributes("-topmost", True)
    default_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../logs"))
    if not os.path.isdir(default_dir):
        default_dir = os.getcwd()

    directory = filedialog.askdirectory(
        title="Select log directory",
        initialdir=default_dir
    )
    root.destroy()

    if not directory:
        print("No directory selected. Exiting.")
        sys.exit(1)

    return directory


# Directory containing CSV files
log_dir = select_log_directory()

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
