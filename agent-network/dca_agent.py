
import sys
import numpy as np
import torch
import torch.nn as nn

sys.path.append('../dca-calculator/src')
from dca_calculator import Session_data


action = np.array([
    'BUY',
    'SELL',
    'HOLD'
])

class TradeEnv():
    def __init__(self):
        self.price = 0.0
        self.date = ''
        self.rsi = 0.0
        self.symbol = ''
        self.ema_12 = 0.0
        self.ema_26 = 0.0
        self.macd = 0.0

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

print("DCA Agent initialized")