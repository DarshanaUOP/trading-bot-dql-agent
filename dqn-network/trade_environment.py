
from datetime import datetime
import numpy as np

from dca_calculator_v2 import DCA_Calculator as DCA_calculator
from order import Order
from session_state_data import SessionState
from csv_logger import CSVLogger
from utills import Utills
from wallet import Wallet
from constant import Constants

class TradingEnvironment:

    def __init__(self, data):
        self.data = data
        self.reset()

    def reset(self):
        self.step_index = 0
        # describe other environment state variables
        self.trade_session_status = SessionState()
        
        # reset the wallet for new training
        self.wallet = Wallet({Constants.USD: Constants.INITIAL_BALANCE_USD, Constants.BTC: 0})
        
        # initialize data logger
        csv_headers = ['date','episode','side','price','balance','session_id','is_new_session','trade_asset','trade_profit','trade_effective_cost','session_effective_cost','session_asset','session_market_value','session_dca','total_profit']
        self.filename = datetime.now().strftime("%Y-%m-%d-%H-%M-%S") + '_data-log.csv'
        self.csv_logger = CSVLogger(self.filename, headers=csv_headers)

        # self.balance = Constants.INITIAL_BALANCE_USD
        self.dca = 0.0
        self.total_profit = 0.0
        return self.get_state()
    
    def get_state(self):
        # TODO - clear out the commented lines
        row = self.data.iloc[self.step_index]

        # collect raw data
        price = row['Open']
        # ema_12 = row['EMA_12']
        # ema_26 = row['EMA_26']
        # macd= row['MACD']

        macd_zscore = row['z_scored_macd']
        norm_rsi = row['norm_rsi']
        norm_stock_d = row['norm_stock_d']

        remaining_balance = self.wallet.get_balance(Constants.USD)

        # process raw data to feed into the model
        # norm_ema_12 = (ema_12 - price) / price
        # norm_ema_26 = (ema_26 - price) / price
        norm_dca = (self.dca - price) / price
        norm_remaining_balance = (remaining_balance - Constants.INITIAL_BALANCE_USD) / Constants.INITIAL_BALANCE_USD
 
        state = np.array([
            # norm_ema_12,
            # norm_ema_26,
            macd_zscore,
            norm_rsi,
            norm_stock_d,
            norm_dca,
            norm_remaining_balance
        ], dtype=np.float32)
        
        return state

    def step(self, action, episode, trade_asset_name):
        # get current price from train data
        current_price = self.data.iloc[self.step_index]['Open']
        # convert action to trade side
        self.side = Utills.get_action(action)
        
        # prevent unrealistic trades
        cost = Constants.FIXED_TRADE_COST
        available_funds = self.wallet.get_balance(Constants.USD)
        
        if self.side == Constants.BUY:
            # avoid buying without funds
            if Constants.FIXED_TRADE_COST > available_funds:
                cost = available_funds
            
        elif self.side == Constants.SELL:
            # avoid selling without assests
            available_assest = self.wallet.get_balance(trade_asset_name)
            required_cost = available_assest * current_price
                    
            if required_cost < Constants.FIXED_TRADE_COST:
                cost = required_cost
    
        order = Order(order_id=self.step_index,
                      date=self.data.iloc[self.step_index]['Date'],
                      symbol=trade_asset_name,
                      price=current_price,
                      cost=cost,
                      side=self.side,
                      status='FILLED',
                      type='MARKET')
        
        # Update the session data with the new order
        self.trade_session_status = DCA_calculator.calculate(order, self.trade_session_status)
        
        if self.trade_session_status is None:
            print("New session status is None, check the DCA calculation logic.")
        
        # self.trade_session_status = new_session_status
        
        # calculation logics
        self.dca = self.trade_session_status.session_dca
        reward = self.trade_session_status.trade_profit
        cost = self.trade_session_status.trade_effective_cost
        
        trade_asset = self.trade_session_status.trade_asset

        self.total_profit += reward

        # update wallet
        if self.side == Constants.SELL:
            # self.balance += cost
            self.wallet.withdraw(trade_asset_name, trade_asset)
            self.wallet.deposit(Constants.USD, (cost + reward))
        if self.side == Constants.BUY:
            # self.balance -= cost
            self.wallet.deposit(trade_asset_name, trade_asset)
            self.wallet.withdraw(Constants.USD, (cost + reward))
            
        self.step_index += 1

        remaining_funds = self.wallet.get_balance(Constants.USD)
        done = (
            self.step_index >= len(self.data) - 1       # end of test data
            or (remaining_funds <= Constants.FIXED_TRADE_COST and self.trade_session_status.is_new_session) # all funds lost
            # or remaining_funds > 2 * Constants.INITIAL_BALANCE_USD     # reach profit goal
            )
        
        next_state = self.get_state()
                
        # save log
        self.append_log(episode, order, remaining_funds)
        
        return next_state, reward, done
    
    def get_wallet(self):
        return self.wallet
    
    def add_asset(self, asset, amount):
        self.wallet.add_asset(asset=asset,amount=amount)

    def append_log(self, episode, order, remaining_funds):
        data = {
            'date': self.data.iloc[self.step_index]['Date'],
            'episode': episode,
            'side': self.side,
            'price': order.price,
            'balance': remaining_funds,
            'session_id': self.trade_session_status.session_id,
            'is_new_session': self.trade_session_status.is_new_session,
            'trade_asset': self.trade_session_status.trade_asset,
            'trade_profit': self.trade_session_status.trade_profit,
            'trade_effective_cost': self.trade_session_status.trade_effective_cost,
            'session_effective_cost': self.trade_session_status.session_effective_cost,
            'session_asset': self.trade_session_status.session_asset,
            'session_market_value': self.trade_session_status.session_market_value,
            'session_dca': self.dca,
            'total_profit': self.total_profit
        }
        self.csv_logger.append_row(data)