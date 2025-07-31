class Session_data:
    def __init__(self, session_id=0, is_new_session=False, current_assert_value=0.0,
                 session_total_amount=0.0, session_total_effective_cost=0.0, session_dca=0.0):
        self.session_id = session_id
        self.is_new_session = is_new_session
        self.current_assert_value = current_assert_value
        self.session_total_amount = session_total_amount
        self.session_total_effective_cost = session_total_effective_cost
        self.session_dca = session_dca
        self.date = ''
        self.price = 0.0
        self.profit = 0.0  