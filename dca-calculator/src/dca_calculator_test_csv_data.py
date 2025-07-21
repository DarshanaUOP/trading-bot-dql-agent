import csv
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
    print(f"Session ID: {result.session_id}, New Session: {result.is_new_session}, "
            f"Current Value: {result.current_assert_value}, Total Amount: {result.session_total_amount}, "
            f"Total Effective Cost: {result.session_total_effective_cost}, DCA: {result.session_dca}")

# Plotting the DCA values over time
dates = [result.date for result in results]
dca_values = [result.session_dca for result in results]
prices = [result.price for result in results]
new_sessions = [result.is_new_session for result in results]

# replace dca = 0 with the price
dca_values = [value if value != 0 else price for value, price in zip(dca_values, prices)]
# convert dates to datetime objects
dates = [datetime.strptime(date, '%Y-%m-%d %H:%M:%S') for date in dates]

plt.figure(figsize=(10, 5))
plt.plot(dates, dca_values, linestyle='-',marker = 'o', color='blue' , label='DCA Value')
plt.plot(dates, prices, linestyle='-', marker='*', color='red', label='Price')
#plot new sessions with vertical lines 
for i, new_session in enumerate(new_sessions):
    if new_session:
        plt.axvline(x=dates[i], color='green', linestyle='--', label='New Session' if i == 0 else "")
plt.xticks(rotation=90)
plt.tight_layout()
plt.title('DCA Over Sessions')
plt.xlabel('Date')
plt.ylabel('DCA Value')
# plt.grid()
plt.legend()
plt.show()