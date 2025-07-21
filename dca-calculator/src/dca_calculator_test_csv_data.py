import csv
from datetime import datetime

from matplotlib import pyplot as plt
from dca_calculator import DCA_initial_value_matrix, Order_list, DCA_calculator

order_list = []

with open('../../dca-calculator/test/calculator-test-data/BTC-transactions.csv', 'r') as file:
    reader = csv.reader(file)
    next(reader)  # Skip header row
    # read only the first 10 rows
    for _ in range(10):
        try:
            row = next(reader)
        except StopIteration:
            break  # Stop if there are fewer than 10 rows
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
    
plt.figure(figsize=(10, 5))
plt.plot([result.date for result in results], [result.session_dca for result in results], marker='o', linestyle='-', color='blue')
plt.title('DCA Over Sessions')
plt.xlabel('Date')
plt.ylabel('DCA Value')
plt.grid()
plt.show()