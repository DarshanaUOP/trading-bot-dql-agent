import csv
import copy

from matplotlib import pyplot as plt
from datetime import datetime
from order import Order
from session_state_data import SessionState
from dca_calculator_v2 import DCA_Calculator

session_state = SessionState()
session_history = []
    
with open('../../../dca-calculator/test/calculator-test-data/BTC-transactions.csv', 'r') as file:
    reader = csv.reader(file)
    next(reader)  # Skip header row

    for row in reader:
        # print(row)
        order = Order(
            order_id=int(row[0]),
            date=datetime.utcfromtimestamp(int(row[1])/1000).strftime('%Y-%m-%d %H:%M:%S'),
            symbol=row[2],
            price=float(row[3]),
            cost=float(row[4]),
            side=row[5],
            status=row[6],
            type=row[7]
        )
        
        # Calculate DCA and append to array 
        session_state = DCA_Calculator.calculate(order=order, last_session_state=session_state)
        print(f"Date: {session_state.date}, SID :{session_state.session_id}, Price: {session_state.price}, DCA : {session_state.session_dca},"
           f"Profit: {session_state.trade_profit}")
        session_history.append(session_state)
        # session_history.append(copy.deepcopy(session_state))
        
print(len(session_history))
for s in session_history:
    print(f"Date: {s.date}, SID :{s.session_id}, Price: {s.price}, DCA : {s.session_dca},"
           f"Profit: {s.trade_profit}")

# for session in session_history:
#     print(f"Date: {session.date}, SID :{session.session_id}, Price: {session.price}, DCA : {session.session_dca},"
#           f"Profit: {session.trade_profit}")

# Plotting the DCA values over time
dates = [result.date for result in session_history]
dca_values = [result.session_dca for result in session_history]
prices = [result.price for result in session_history]
new_sessions = [result.is_new_session for result in session_history]
profits = [result.trade_profit for result in session_history]
# cummulative profit over time
cumulative_profit = [sum(profits[:i+1]) for i in range(len(profits))]


# print the sum of cumulative profit
len_cumulative_profit = len(cumulative_profit)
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
