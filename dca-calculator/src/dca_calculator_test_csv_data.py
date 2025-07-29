import csv
import mplfinance as mpf
from dca_calculator import DCA_initial_value_matrix, Order_list, DCA_calculator
import os
import pandas as pd

from datetime import datetime
from matplotlib import pyplot as plt
from dca_calculator import DCA_initial_value_matrix, Order_list, DCA_calculator

order_list = []

with open('../../dca-calculator/test/calculator-test-data/BTC-transactions.csv', 'r') as file:
    reader = csv.reader(file)
    next(reader)  # Skip header row
    # read only the first 10 rows
    for row in reader:
        print(row)  # This will print each row of the CSV file
        order = Order_list(
            order_id=int(row[0]),
            date=datetime.utcfromtimestamp(int(row[1])/1000).strftime('%Y-%m-%d %H:%M:%S'),
            symbol=row[2],
            price=float(row[3]),
            cost=float(row[4]),
            side=row[5],
            status=row[6],
            type=row[7]
        )
        order_list.append(order)

# Print the order list to verify
# for order in order_list:
#     print(f"Order ID: {order.order_id}, Date: {order.date}, Symbol: {order.symbol}, "
#           f"Price: {order.price}, Cost: {order.cost}, Side: {order.side}, "
#           f"Status: {order.status}, Type: {order.type}")
    
dca_initial_value_matrix = DCA_initial_value_matrix()
results = DCA_calculator.session_dca_calculator(order_list, dca_initial_value_matrix)

for result in results:
    print(f"Date: {result.date}, SID: {result.session_id}, New: {result.is_new_session}, "
            f"Current Value: {round(result.current_assert_value,4)}, Total Amount: {round(result.session_total_amount,6)}, "
            f"Total Eff Cost: {round(result.session_total_effective_cost,4)}, DCA: {round(result.session_dca,4)}, "
            f"Profit: {round(result.profit,4)},  Price: {round(result.price,4)}")


# Plotting the DCA values over time
dates = [result.date for result in results]
dca_values = [result.session_dca for result in results]
prices = [result.price for result in results]
new_sessions = [result.is_new_session for result in results]
profits = [result.profit for result in results]
# cummulative profit over time
cumulative_profit = [sum(profits[:i+1]) for i in range(len(profits))]

# print the sum of cumulative profit
len_cumulative_profit = len(cumulative_profit)
print(f"Length of cumulative profit: {len_cumulative_profit}")
total_profit = cumulative_profit[len_cumulative_profit - 1]
print(f"Total Profit: {total_profit}")

# replace dca = 0 with the price
dca_values = [value if value != 0 else price for value, price in zip(dca_values, prices)]
# convert dates to datetime objects
dates = [datetime.strptime(date, '%Y-%m-%d %H:%M:%S') for date in dates]

# Create a figure and axis for the plot
fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

# --- First subplot: DCA and Price ---
axs[0].plot(dates, dca_values, linestyle='-', marker='o', color='blue', label='DCA Value')
axs[0].plot(dates, prices, linestyle='-', marker='*', color='red', label='Price')

for i, new_session in enumerate(new_sessions):
    if new_session:
        axs[0].axvline(x=dates[i], color='green', linestyle='--', label='New Session' if i == 0 else "")

axs[0].set_title('DCA Over Sessions')
axs[0].set_ylabel('DCA Value')
axs[0].legend()
axs[0].grid()

# --- Second subplot: Cumulative Profit ---
axs[1].plot(dates, cumulative_profit, linestyle='-', marker='o', color='purple', label='Cumulative Profit')
axs[1].set_title('Cumulative Profit Over Sessions')
axs[1].set_xlabel('Date')
axs[1].set_ylabel('Cumulative Profit')
axs[1].legend()
axs[1].grid()

# Rotate x-axis labels only once, since x is shared
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()
