
# variable naming convension
# use: 
#   1. trade_*    - for trade related values
#   2. session_*  - for session related values
#   3. *_cost     - amount in base currency (ex: USD, USDT, LKR)
#   4. *_asset    - amount in asset

class SessionState:
    def __init__(self):
        self.date = ''
        self.price = 0.0
        self.session_id = 0
        self.is_new_session = False
        
        self.trade_asset = 0.0              # filled_amount
        self.trade_profit = 0.0             # profit
        self.trade_effective_cost = 0.0     # transaction_effective_cost

        self.session_effective_cost = 0.0   # session_total_effective_cost
        self.session_asset = 0.0            # session_total_amount
        self.session_market_value = 0.0             # current_assert_value
        self.session_dca = 0.0              # session_dca
        
        
        
