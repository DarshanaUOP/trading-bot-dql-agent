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

    def reset(self, start_index=0 , trade_asset=Constants.BTC):
        """
        Reset the environment for a new episode.
        start_index: row to begin from (randomised by the trainer to reduce overfitting).
        """
        self.step_index = start_index
        self.trade_session_status = SessionState()

        # Reset wallet for new episode
        self.wallet = Wallet({Constants.USD: Constants.INITIAL_BALANCE_USD, Constants.BTC: 0})
         # add asset to wallet only if it is not already present
        try:
            self.wallet.get_balance(trade_asset)
        except KeyError:
            self.add_asset(trade_asset, 0)

        # Initialize data logger
        csv_headers = [
            'date', 'episode', 'side', 'price', 'balance', 'session_id', 'is_new_session',
            'trade_asset', 'trade_profit', 'trade_effective_cost', 'session_effective_cost',
            'session_asset', 'session_market_value', 'session_dca', 'total_profit'
        ]
        self.filename = datetime.now().strftime("%Y-%m-%d-%H-%M-%S") + '_data-log.csv'
        self.csv_logger = CSVLogger(self.filename, headers=csv_headers)

        self.dca = 0.0
        self.total_profit = 0.0
        return self.get_state(trade_asset)

    def get_state(self, trade_asset_name):
        row = self.data.iloc[self.step_index]

        price           = row['Open']
        macd_zscore     = row['z_scored_macd']
        norm_rsi        = row['norm_rsi']
        norm_stock_d    = row['norm_stock_d']

        remaining_balance = self.wallet.get_balance(Constants.USD)
        asset_balance       = self.wallet.get_balance(trade_asset_name)

        # How far DCA is below/above current price  (0 when no position)
        norm_dca = (self.dca - price) / price if self.dca > 0 else 0.0

        # Wallet exposure as fraction of starting capital  [0, 1]
        norm_remaining_balance = remaining_balance / Constants.INITIAL_BALANCE_USD

        # BTC position value as fraction of starting capital  [0, ~N]
        norm_asset_held = (asset_balance * price) / Constants.INITIAL_BALANCE_USD

        state = np.array([
            macd_zscore,
            norm_rsi,
            norm_stock_d,
            norm_dca,
            norm_remaining_balance,
            norm_asset_held,          # NEW — lets agent know its position size
        ], dtype=np.float32)

        return state

    def step(self, action, episode, trade_asset_name):
        current_price = self.data.iloc[self.step_index]['Open']
        self.side = Utills.get_action(action)

        # Prevent unrealistic trades
        cost            = Constants.FIXED_TRADE_COST
        available_funds = self.wallet.get_balance(Constants.USD)

        if self.side == Constants.BUY:
            if Constants.FIXED_TRADE_COST > available_funds:
                cost = available_funds

        elif self.side == Constants.SELL:
            available_asset  = self.wallet.get_balance(trade_asset_name)
            required_cost    = available_asset * current_price
            if required_cost < Constants.FIXED_TRADE_COST:
                cost = required_cost

        order = Order(
            order_id = self.step_index,
            date     = self.data.iloc[self.step_index]['Date'],
            symbol   = trade_asset_name,
            price    = current_price,
            cost     = cost,
            side     = self.side,
            status   = 'FILLED',
            type     = 'MARKET',
        )

        # Update DCA session
        self.trade_session_status = DCA_calculator.calculate(order, self.trade_session_status)

        if self.trade_session_status is None:
            print("New session status is None — check DCA calculation logic.")

        self.dca  = self.trade_session_status.session_dca
        profit    = self.trade_session_status.trade_profit
        cost      = self.trade_session_status.trade_effective_cost
        trade_asset = self.trade_session_status.trade_asset

        self.total_profit += profit

        # Update wallet balances
        if self.side == Constants.SELL:
            self.wallet.withdraw(trade_asset_name, trade_asset)
            self.wallet.deposit(Constants.USD, cost + profit)
        if self.side == Constants.BUY:
            self.wallet.deposit(trade_asset_name, trade_asset)
            self.wallet.withdraw(Constants.USD, cost + profit)

        self.step_index += 1

        remaining_funds = self.wallet.get_balance(Constants.USD)
        done = (
            self.step_index >= len(self.data) - 1
            or (remaining_funds <= Constants.FIXED_TRADE_COST
                and self.trade_session_status.is_new_session)
        )

        next_state = self.get_state(self, trade_asset_name)
        self.append_log(episode, order, remaining_funds)

        # Return raw profit — reward shaping is done in main_trainer
        return next_state, profit, done

    def get_wallet(self):
        return self.wallet

    def add_asset(self, asset, amount):
        self.wallet.add_asset(asset, amount)

    def append_log(self, episode, order, remaining_funds):
        data = {
            'date':                   self.data.iloc[self.step_index]['Date'],
            'episode':                episode,
            'side':                   self.side,
            'price':                  order.price,
            'balance':                remaining_funds,
            'session_id':             self.trade_session_status.session_id,
            'is_new_session':         self.trade_session_status.is_new_session,
            'trade_asset':            self.trade_session_status.trade_asset,
            'trade_profit':           self.trade_session_status.trade_profit,
            'trade_effective_cost':   self.trade_session_status.trade_effective_cost,
            'session_effective_cost': self.trade_session_status.session_effective_cost,
            'session_asset':          self.trade_session_status.session_asset,
            'session_market_value':   self.trade_session_status.session_market_value,
            'session_dca':            self.dca,
            'total_profit':           self.total_profit,
        }
        self.csv_logger.append_row(data)