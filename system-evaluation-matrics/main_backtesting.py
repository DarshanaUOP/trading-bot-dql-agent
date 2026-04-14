import os
import sys
import re
import numpy as np
import pandas as pd

# Add dqn-network to path for imports
sys.path.append(os.path.abspath(path='../dqn-network'))

from trade_environment import TradingEnvironment
from agent import DQNAgent
from data_loader import load_data
from constant import Constants

TRADE_ASSET = 'AVAX'
MODELS_DIR = '../dqn-network/models/'
DATA_FILE = f'../dataset/calculated-data/set2/{TRADE_ASSET}-USD-calculated.csv'

def load_model(agent, model_path):
    """Load model weights from file"""
    agent.model.load_weights(model_path)

def get_latest_checkpoint(model_dir):
    """Find the latest saved model and return (path, episode_num)"""
    import glob
    models = glob.glob(os.path.join(model_dir, "model_episode_*.h5"))
    if not models:
        return None, 0
    # Extract episode number using regex
    models.sort(key=lambda x: int(re.search(r"model_episode_(\d+).h5", x).group(1)))
    latest_model = models[-1]
    latest_episode = int(re.search(r"model_episode_(\d+).h5", latest_model).group(1))
    return latest_model, latest_episode

def backtest(agent, env, episodes=1, episode_offset=0):
    results = []
    for ep in range(episodes):
        state = env.reset()
        # set balance to trade
        env.add_asset(TRADE_ASSET, 0.0)

        bal = env.get_wallet().get_balance('USD')
        print(f'balance ==== {bal}')


        done = False
        total_reward = 0
        while not done:
            action = agent.act(state)

            # avoid sell or hold without assets available
            if (action == 0 or action == 2) and env.wallet.get_balance(TRADE_ASSET) == 0:
                action = 1
            elif (action == 1) and env.wallet.get_balance(Constants.USD) == 0:
                action = 0

            next_state, reward, done = env.step(action, episode_offset + ep + 1, TRADE_ASSET)
            total_reward += reward
            state = next_state
        results.append(total_reward)
        print(f"Episode {ep+1}: Total Reward = {total_reward}")
    return results

def main():
    # Load environment and agent
    data = load_data(DATA_FILE)
    env = TradingEnvironment(data)
    state_size = env.get_state().shape[0]
    action_size = 3  # HOLD, BUY, SELL
    agent = DQNAgent(state_size, action_size)

    # Get latest model for backtesting
    latest_model, latest_episode = get_latest_checkpoint(MODELS_DIR)

    if latest_model:
        print(f"Loading model from {latest_model} (episode {latest_episode})")
        load_model(agent, latest_model)
        rewards = backtest(agent, env, episodes=5, episode_offset=latest_episode)
        print(f"Average Reward: {np.mean(rewards)}")
        print(f"Std Dev: {np.std(rewards)}")
    else:
        print("No models found in models directory")

if __name__ == "__main__":
    main()