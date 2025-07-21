import csv
from dca_calculator import Order_list

order_list = []

with open('../../dca-calculator/test/calculator-test-data/BTC-transactions.csv', 'r') as file:
    reader = csv.reader(file)
    next(reader)  # Skip header row
    for row in reader:
        print(row)  # This will print each row of the CSV file
        
        order = Order_list(
            order_id=int(row[0]),
            date=row[1],
            symbol=row[2],
            price=float(row[3]),
            cost=float(row[4]),
            side=row[5],
            status=row[6],
            type=row[7]
        )
        order_list.append(order)

# Print the order list to verify
for order in order_list:
    print(f"Order ID: {order.order_id}, Date: {order.date}, Symbol: {order.symbol}, "
          f"Price: {order.price}, Cost: {order.cost}, Side: {order.side}, "
          f"Status: {order.status}, Type: {order.type}")