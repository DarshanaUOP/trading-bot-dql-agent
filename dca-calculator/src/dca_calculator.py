from session_data import Session_data 

class Order:
    def __init__(self, order_id=None, date='', symbol='', price=0.0, cost=0.0, side='', status='', type=''):
        self.order_id = order_id
        self.date = date
        self.symbol = symbol
        self.price = price
        self.cost = cost
        self.side = side
        self.status = status
        self.type = type
        
class DCA_calculator:
    def session_dca_calculator(order_list, session_data_reference_matrix):
        """
        Calculate DCA values based on the order list and session data reference matrix.
        :param order_list: List of Order objects
        :param session_data_reference_matrix: Session_data object for reference, this will be used to initialize the session data. 
        :return: List of Session_data objects with calculated DCA values.
        """
        is_new_session = False
        profit = 0.0
        filled_amount = 0.0
        transaction_effective_cost = 0.0
        
        session_id = 0
        current_assert_value = 0.0
        session_total_amount = 0.0
        session_total_effective_cost = 0.0
        session_dca = 0.0
        
        if session_data_reference_matrix is not None:
            session_id = session_data_reference_matrix.session_id
            current_assert_value = session_data_reference_matrix.current_assert_value
            session_total_amount = session_data_reference_matrix.session_total_amount
            session_total_effective_cost = session_data_reference_matrix.session_total_effective_cost
            session_dca = session_data_reference_matrix.session_dca
        
        session_data_list = []
        
        for order in order_list:
            # 0. calculate filled amount
            filled_amount = order.cost / order.price
            
            # 1. caclulate profit
            if order.side == 'SELL':
                profit = (order.price - session_dca) * filled_amount
            else:
                profit = 0.0
            
            # 3. transaction Effective cost
            transaction_effective_cost = order.cost - profit
            
            # B. calculate session ID
            # C. is new session
            if current_assert_value <= 1.0:
                session_id += 1
                is_new_session = True
            else:
                is_new_session = False
            
            # 4. session total effective cost
            if is_new_session:
                session_total_effective_cost = transaction_effective_cost
            else:
                if order.side == 'BUY':
                    session_total_effective_cost += transaction_effective_cost
                if order.side == 'SELL':
                    session_total_effective_cost -= transaction_effective_cost
            
            # 2. session total amount
            if is_new_session:
                session_total_amount = filled_amount
            else:
                if order.side == 'BUY':
                    session_total_amount += filled_amount
                if order.side == 'SELL':
                    session_total_amount -= filled_amount

            # A. current assert value
            current_assert_value = session_total_amount * order.price
            
            # 5. session DCA
            if session_total_amount != 0:
                session_dca = session_total_effective_cost / session_total_amount
            else:
                session_dca = 0

            # Append session data
            session_data = Session_data()
            session_data.session_id = session_id
            session_data.is_new_session = is_new_session
            session_data.current_assert_value = current_assert_value
            session_data.session_total_amount = session_total_amount
            session_data.session_total_effective_cost = session_total_effective_cost
            session_data.session_dca = session_dca
            session_data.date = order.date
            session_data.price = order.price
            session_data.profit = profit

            session_data_list.append(session_data)

        return session_data_list

