import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog

# Bins count
BINS = 75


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

# Collect all non-empty CSV files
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

# Filter rows with BUY or SELL
filtered_data = combined_data[combined_data['side'].isin(['BUY', 'SELL'])].copy()

# Calculate difference: (price - session_dca)
filtered_data['dca_diff'] = filtered_data['price'] - filtered_data['session_dca'] 

# Separate BUY and SELL data
buy_data = filtered_data[filtered_data['side'] == 'BUY']['dca_diff']
sell_data = filtered_data[filtered_data['side'] == 'SELL']['dca_diff']

# Plot histograms in subplots
fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

axes[0].hist(buy_data, bins=BINS, color='green', alpha=0.7)
axes[0].set_title('Distribution of (price - session_dca) for BUY')
axes[0].set_ylabel('Frequency')
axes[0].grid(True)

axes[1].hist(sell_data, bins=BINS, color='red', alpha=0.7)
axes[1].set_title('Distribution of (price - session_dca) for SELL')
axes[1].set_xlabel('price - session_dca')
axes[1].set_ylabel('Frequency')
axes[1].grid(True)

plt.tight_layout()
plt.show()
