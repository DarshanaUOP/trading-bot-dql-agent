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

# Check if directory exists
if not os.path.exists(log_dir):
    raise FileNotFoundError(f"The directory '{log_dir}' does not exist.")

# Read and keep only non-empty CSV files
dataframes = []
for file in os.listdir(log_dir):
    if file.endswith('.csv'):
        path = os.path.join(log_dir, file)
        df = pd.read_csv(path)
        if not df.empty and df.dropna(how='all', axis=1).shape[1] > 0:
            dataframes.append(df)

if not dataframes:
    raise ValueError("No valid non-empty CSV files found in the 'logs' directory.")

# Combine all non-empty DataFrames
combined_data = pd.concat(dataframes)

# Convert 'date' to datetime
combined_data['date'] = pd.to_datetime(combined_data['date'])

# Filter where side is BUY or SELL
filtered_data = combined_data[combined_data['side'].isin(['BUY', 'SELL'])]

# Get input from user
N = int(input("Enter the number of last episodes to plot: "))

# Get the last N unique episodes sorted
episodes = sorted(filtered_data['episode'].unique())[-N:]

# Plot only the last N episodes
plt.figure(figsize=(14, 6))

for episode in episodes:
    episode_data = filtered_data[filtered_data['episode'] == episode]
    plt.plot(
        episode_data['date'],
        episode_data['total_profit'],
        linewidth=1,
        label=f'Episode {episode}'
    )

    # Label the last point with episode number
    if not episode_data.empty:
        last_row = episode_data.iloc[-1]
        plt.text(
            last_row['date'],
            last_row['total_profit'] + 1,
            f'E{episode}',
            fontsize=8,
            ha='center',
            va='bottom'
        )

plt.title(f'Total Profit Over Time (Last {N} Episodes)')
plt.xlabel('Date')
plt.ylabel('Total Profit')
plt.xticks(rotation=90)
plt.grid(True)
plt.tight_layout()
plt.show()
