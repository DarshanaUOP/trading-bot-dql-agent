
from datetime import datetime
import numpy as np
import sys
import os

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
        csv_headers = ['date','episode','side','price','balance','session_id','is_new_session','trade_asset','trade_profit','trade_effective_cost','session_effective_cost','session_asset','session_cost','session_dca','total_profit']
        self.filename = datetime.now().strftime("%Y-%m-%d-%H-%M-%S") + '_data-log.csv'
        self.csv_logger = CSVLogger(self.filename, headers=csv_headers)

        # self.balance = Constants.INITIAL_BALANCE_USD
        self.dca = 0.0
        self.total_profit = 0.0
        return self.get_state()
    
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
            self.wallet.get_balance(Constants.USD),       # available trade variables
        ], dtype=np.float32)
        
        return state

    def step(self, action, episode):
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
            print(f"BUY: funds={available_funds} : cost={cost}")
            
        elif self.side == Constants.SELL:
            # avoid selling without assests
            available_assest = self.wallet.get_balance(Constants.BTC)
            required_cost = available_assest * current_price
                    
            if required_cost < Constants.FIXED_TRADE_COST:
                cost = required_cost
                
            print(f"SELL: funds={available_funds} : assests={available_assest} : req_cost ={required_cost}: cost={cost}")

    
        order = Order(order_id=self.step_index,
                      date=self.data.iloc[self.step_index]['Date'],
                      symbol=Constants.BTC,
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
            self.wallet.withdraw(Constants.BTC, trade_asset)
            self.wallet.deposit(Constants.USD, (cost + reward))
        if self.side == Constants.BUY:
            # self.balance -= cost
            self.wallet.deposit(Constants.BTC, trade_asset)
            self.wallet.withdraw(Constants.USD, (cost + reward))
            
        self.step_index += 1

        fiat_balance = self.wallet.get_balance(Constants.USD)
        done = (
            self.step_index >= len(self.data) - 1       # end of test data
            or fiat_balance <= 0                        # no balance to trade
            or fiat_balance > 1.25 * Constants.INITIAL_BALANCE_USD     # reach profit goal
            )
        
        next_state = self.get_state()
                
        # save log
        self.append_log(episode, order, fiat_balance)
        
        return next_state, reward, done
    
    def get_wallet(self):
        return self.wallet
    
    def append_log(self, episode, order, fiat_balance):
        data = {
            'date': self.data.iloc[self.step_index]['Date'],
            'episode': episode,
            'side': self.side,
            'price': order.price,
            'balance': fiat_balance,
            'session_id': self.trade_session_status.session_id,
            'is_new_session': self.trade_session_status.is_new_session,
            'trade_asset': self.trade_session_status.trade_asset,
            'trade_profit': self.trade_session_status.trade_profit,
            'trade_effective_cost': self.trade_session_status.trade_effective_cost,
            'session_effective_cost': self.trade_session_status.session_effective_cost,
            'session_asset': self.trade_session_status.session_asset,
            'session_cost': self.trade_session_status.session_cost,
            'session_dca': self.dca,
            'total_profit': self.total_profit
        }
        self.csv_logger.append_row(data)