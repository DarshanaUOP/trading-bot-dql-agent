
import numpy as np
import sys

sys.path.append('../dca-calculator/src')
from dca_calculator import DCA_calculator, Order
from session_data import Session_data

FIXED_TRADE_COST = 10  # Example fixed cost for each trade
INITIAL_BALANCE = 1000  # Initial balance for the trading environment

class TradingEnvironment:
    def __init__(self, data):
        self.data = data
        self.reset()

    def reset(self):
        self.step_index = 0
        # describe other environment state variables
        self.trade_session_status = Session_data()
        self.balance = INITIAL_BALANCE
        self.dca = 0.0
        return self.get_state()
    
    def get_state(self):
        row = self.data.iloc[self.step_index]
        price = row['Open']
        state = np.array([
            price,                                  # available variable - price
            row['EMA_12'],                          # calculated market variables
            row['EMA_26'],
            row['MACD'],
            row['RSI'], 
            self.dca,    # calculated trade variables
            self.balance,  # available trade variables
        ], dtype=np.float32)
        return state
    
    def step(self, action):
        current_price = self.data.iloc[self.step_index]['Open']
        
        # Action: 0 = Hold, 1 = Buy, 2 = Sell
        self.side = 'HOLD'
        if action == 1:
            self.side = 'BUY'
        elif action == 2:
            self.side = 'SELL'
            
        order = Order(order_id=self.step_index,
                      date=self.data.iloc[self.step_index]['Date'],
                      symbol='BTC',
                      price=current_price,
                      cost=FIXED_TRADE_COST,
                      side=self.side,
                      status='FILLED',
                      type='MARKET')

        order_list = []
        order_list.append(order)
        # Update the session data with the new order
        new_session_status = DCA_calculator.session_dca_calculator(order_list, self.trade_session_data)
        
        # for result in new_session_status:
        #     print(f"Date: {result.date}, SID: {result.session_id}, New: {result.is_new_session}, "
        #             f"Current Value: {round(result.current_assert_value,4)}, Total Amount: {round(result.session_total_amount,6)}, "
        #             f"Total Eff Cost: {round(result.session_total_effective_cost,4)}, DCA: {round(result.session_dca,4)}, "
        #             f"Profit: {round(result.profit,4)},  Price: {round(result.price,4)}")


        if new_session_status is None:
            print("New session status is None, check the DCA calculation logic.")
        
        self.trade_session_data = new_session_status[0]
        
        self.dca = self.trade_session_data.session_dca
        reward = self.trade_session_data.profit
        self.step_index += 1
        
        done = (self.step_index >= len(self.data) - 1 
                or self.balance <= 0 
                )
        
        next_state = self.get_state()
        return next_state, reward, done