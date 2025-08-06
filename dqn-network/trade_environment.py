
from datetime import datetime
import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'dca-calculator', 'src', 'v2'))
from dca_calculator_v2 import DCA_Calculator as DCA_calculator
from order import Order
from session_state_data import SessionState
from csv_logger import CSVLogger

class TradingEnvironment:

    FIXED_TRADE_COST = 10  # Example fixed cost for each trade
    INITIAL_BALANCE = 1000  # Initial balance for the trading environment

    def __init__(self, data):
        self.data = data
        self.reset()

    def reset(self):
        self.step_index = 0
        # describe other environment state variables
        self.trade_session_status = SessionState()
        
        # initialize data logger
        csv_headers = ['date','episode','side','price','balance','session_id','is_new_session','trade_asset','trade_profit','trade_effective_cost','session_effective_cost','session_asset','session_cost','session_dca','total_profit']
        self.filename = datetime.now().strftime("%Y-%m-%d-%H-%M-%S") + '_data-log.csv'
        self.csv_logger = CSVLogger(self.filename, headers=csv_headers)

        self.balance = TradingEnvironment.INITIAL_BALANCE
        self.dca = 0.0
        self.total_profit = 0.0
        return self.get_state()
    
    def append_log(self, episode):
        data = {
            'date': self.data.iloc[self.step_index]['Date'],
            'episode': episode,
            'side': self.side,
            'price': self.data.iloc[self.step_index]['Open'],
            'balance': self.balance,
            'session_id': self.trade_session_status.session_id,
            'is_new_session': self.trade_session_status.is_new_session,
            'trade_asset': self.trade_session_status.trade_asset,
            'trade_profit': self.trade_session_status.trade_profit,
            'trade_effective_cost': self.trade_session_status.trade_effective_cost,
            'session_effective_cost': self.trade_session_status.session_effective_cost,
            'session_asset': self.trade_session_status.session_asset,
            'session_cost': self.trade_session_status.session_cost,
            'session_dca': self.trade_session_status.session_dca,
            'total_profit': self.total_profit
        }
        self.csv_logger.append_row(data)
    
    def get_state(self):
        row = self.data.iloc[self.step_index]
        price = row['Open']
        state = np.array([
            price,              # available variable - price
            row['EMA_12'],      # calculated market variables
            row['EMA_26'],
            row['MACD'],
            row['RSI'], 
            self.dca,           # calculated trade variables
            self.balance,       # available trade variables
        ], dtype=np.float32)
        
        return state
    
    def step(self, action, episode):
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
                      cost=TradingEnvironment.FIXED_TRADE_COST,
                      side=self.side,
                      status='FILLED',
                      type='MARKET')

        # Update the session data with the new order
        new_session_status = DCA_calculator.calculate(order, self.trade_session_status)

        # for result in new_session_status:
        #     print(f"Date: {result.date}, SID: {result.session_id}, New: {result.is_new_session}, "
        #             f"Current Value: {round(result.current_assert_value,4)}, Total Amount: {round(result.session_total_amount,6)}, "
        #             f"Total Eff Cost: {round(result.session_total_effective_cost,4)}, DCA: {round(result.session_dca,4)}, "
        #             f"Profit: {round(result.profit,4)},  Price: {round(result.price,4)}")


        if new_session_status is None:
            print("New session status is None, check the DCA calculation logic.")
        
        self.trade_session_status = new_session_status
        
        # calculation logics
        self.dca = self.trade_session_status.session_dca
        reward = self.trade_session_status.trade_profit
        cost = self.trade_session_status.trade_effective_cost

        self.total_profit += reward

        if self.side == 'SELL':
            self.balance += cost
        if self.side == 'BUY':
            self.balance -= cost
        
        self.step_index += 1
        
        # save log
        self.append_log(episode)

        done = (
            self.step_index >= len(self.data) - 1       # end of test data
            or self.balance <= 0.75 * TradingEnvironment.INITIAL_BALANCE   # lost more than 25%
            or self.balance <= 0                        # no balance to trade
            or self.balance > 1.1 * TradingEnvironment.INITIAL_BALANCE     # reach profit goal
            )
        
        next_state = self.get_state()
        return next_state, reward, done