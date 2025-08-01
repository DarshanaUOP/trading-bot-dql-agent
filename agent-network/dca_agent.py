
import sys
import numpy as np
import torch
import torch.nn as nn

sys.path.append('../dca-calculator/src')
from session_data import Session_data
from dca_calculator import Order, DCA_calculator

action = np.array([
    'BUY',
    'SELL',
    'HOLD'
])

trade_fixed_cost = 10  # Example fixed cost for each trade
expected_profit = 10.0

reference_matrix = Session_data()
trade_history = []

class TradeEnv():
    def __init__(self):
        self.price = 0.0
        self.date = ''
        self.rsi = 0.0
        self.symbol = ''
        self.ema_12 = 0.0
        self.ema_26 = 0.0
        self.macd = 0.0
        self.state = Session_data()
    
    def step(self, action):
        """
        Perform a step in the environment based on the action taken.
        :param action: Action to be performed (BUY, SELL, HOLD)
        :return: New state, reward, done flag, and additional info
        """
        order = Order()
        # Set order attributes based on the current state and action
        order.date = self.date
        order.symbol = self.symbol
        order.price = self.price
        order.cost = trade_fixed_cost
        order.side = action
        order.status = 'FILLED'
        order.type = 'MARKET'
        
        reference_matrix = DCA_calculator.session_dca_calculator([order], reference_matrix)

        # Update trade history
        trade_history.append(reference_matrix)

        # Calculate reward based on the action taken
        reward = reference_matrix.profit
        new_state = reference_matrix
        if reward > expected_profit:
            done = True
        else:
            done = False
        self.state = new_state
        return new_state, reward, done

class State():
    def __init__(self):
        self.session_data = Session_data()

class DQN(nn.Module):
    def __init__(self, input_size, output_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x
