
from dca_calculator import DCA_initial_value_matrix, Order_list
from dca_calculator import DCA_calculator

# Test the DCA calculator
if __name__ == "__main__":
    order_list = [
        Order_list(order_id=1, date='2023-01-01', symbol='BTC', price=30000, cost=1500, side='buy', status='filled', type='market'),
        Order_list(order_id=2, date='2023-01-02', symbol='BTC', price=31000, cost=1600, side='buy', status='filled', type='market'),
        Order_list(order_id=3, date='2023-01-03', symbol='BTC', price=32000, cost=1700, side='sell', status='filled', type='market'),
    ]

    dca_initial_value_matrix = DCA_initial_value_matrix()
    results = DCA_calculator.session_dca_calculator(order_list, dca_initial_value_matrix)

    for result in results:
        print(f"Session ID: {result.session_id}, New Session: {result.is_new_session}, "
              f"Current Value: {result.current_assert_value}, Total Amount: {result.session_total_amount}, "
              f"Total Effective Cost: {result.session_total_effective_cost}, DCA: {result.session_dca}")