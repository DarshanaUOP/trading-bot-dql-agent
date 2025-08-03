
import numpy as np
import sys

sys.path.append('../dca-calculator/src')
from dca_calculator import DCA_calculator, Order
from session_data import Session_data

FIXED_TRADE_COST = 10  # Example fixed cost for each trade

class TradingEnvironment:
    def __init__(self, data):
        self.data = data
        self.trade_session_data = Session_data()
        self.reset()

    def reset(self):
        self.step_index = 0
        # describe other environment state variables
        self.dca = 0.0
        return self.get_state()
    
    def get_state(self):
        row = self.data.iloc[self.step_index]
        price = row['OPEN']
        state = np.array([
            price,          # available variable - price
            row['EMA_12'],  # calculated market variables
            row['EMA_26'],
            row['MACD'],
            row['RSI'], 
            self.dca,       # calculated trade variables
        ], dtype=np.float32)
        return state
    
    def step(self, action):
        current_price = self.data.iloc[self.step_index]['OPEN']
        old_dca = self.trade_session_data.session_dca
        
        # Action: 0 = Hold, 1 = Buy, 2 = Sell
        if action == 1:
            side = 'BUY'
        elif action == 2:
            side = 'SELL'

        order = Order(order_id=self.step_index,
                      date=self.data.iloc[self.step_index]['DATE'],
                      symbol=self.data.iloc[self.step_index]['SYMBOL'],
                      price=current_price,
                      cost=FIXED_TRADE_COST,
                      side=side,
                      status='FILLED',
                      type='MARKET')

        new_session_status = DCA_calculator.session_dca_calculator([order], self.trade_session_data)

        self.trade_session_data = new_session_status
        
        self.dca = new_session_status.session_dca
        reward = self.trade_session_data.profit
        self.step_index += 1
        
        done = self.step_index >= len(self.data) - 1
        next_state = self.get_state()
        return next_state, reward, done, self.trade_session_data