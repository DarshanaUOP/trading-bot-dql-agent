import csv
import matplotlib.pyplot as plt
from datetime import datetime
import argparse
import os
import sys
import tkinter as tk
from tkinter import filedialog

def select_log_file():
    root = tk.Tk()
    root.withdraw()
    root.wm_attributes("-topmost", True)
    default_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../logs"))
    if not os.path.isdir(default_dir):
        default_dir = os.getcwd()

    file_path = filedialog.askopenfilename(
        title="Select log CSV file",
        initialdir=default_dir,
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    root.destroy()

    if not file_path:
        print("No file selected. Exiting.")
        sys.exit(1)

    return file_path

def main(file_name=None):
    if not file_name:
        file_path = select_log_file()
    elif os.path.isabs(file_name) or os.path.isfile(file_name):
        file_path = file_name
    else:
        file_path = os.path.join("../logs", file_name)

    # Read CSV file
    with open(file_path, 'r') as file:
        reader = csv.DictReader(file)
        data = [row for row in reader]

    # Convert data types
    for row in data:
        row['date'] = datetime.strptime(row['date'], '%Y-%m-%d')
        row['price'] = float(row['price'])
        row['session_dca'] = float(row['session_dca'])
        row['total_profit'] = float(row['total_profit'])
        row['side'] = row['side']

    # Extract lists for plotting
    dates = [row['date'] for row in data]
    prices = [row['price'] for row in data]
    session_dcas = [row['session_dca'] for row in data]
    session_dcas = [value if value != 0 else price for value, price in zip(session_dcas, prices)]
    total_profits = [row['total_profit'] for row in data]
    side = [row['side'] for row in data]

    # Create subplots
    fig, axs = plt.subplots(nrows=2, ncols=1, figsize=(10, 8), sharex=True)
    fig.suptitle(file_name)

    # Plot Price with BUY/SELL markers
    for dt, pr, sd in zip(dates, prices, side):
        if sd == 'BUY':
            axs[0].scatter(dt, pr, color='green', marker='o',
                           label='BUY' if 'BUY' not in axs[0].get_legend_handles_labels()[1] else "")
        elif sd == 'SELL':
            axs[0].scatter(dt, pr, color='red', marker='o',
                           label='SELL' if 'SELL' not in axs[0].get_legend_handles_labels()[1] else "")
    axs[0].plot(dates, prices, label='Price')
    axs[0].plot(dates, session_dcas, label='Session DCA', color='orange')
    axs[0].set_ylabel('Price / Session DCA')
    axs[0].legend()
    axs[0].grid()

    # Plot Total Profit
    axs[1].plot(dates, total_profits, label='Total Profit', color='green')
    axs[1].set_ylabel('Total Profit')
    axs[1].legend()
    axs[1].grid()

    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot trading data from a CSV log file.")
    parser.add_argument(
        "file",
        nargs="?",
        default=None,
        help="CSV file name inside the 'logs' directory (leave empty to browse)"
    )
    args = parser.parse_args()
    main(args.file)
