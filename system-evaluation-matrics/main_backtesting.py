import os
import sys
import numpy as np
import pandas as pd

# Add dqn-network to path for imports
sys.path.append(os.path.abspath(path='../dqn-network'))

from trade_environment import TradingEnvironment
from agent import DQNAgent
from data_loader import load_data

MODELS_DIR = './dqn-network/models/'
DATA_FILE = './dataset/calculated-data/set2/AVAX-USD-calculated.csv'  

def load_model(agent, model_name):
    model_path = os.path.join(MODELS_DIR, model_name)
    agent.load(model_path)

def backtest(agent, env, episodes=1):
    results = []
    for ep in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0
        while not done:
            action = agent.act(state, evaluate=True)
            next_state, reward, done, info = env.step(action)
            total_reward += reward
            state = next_state
        results.append(total_reward)
        print(f"Episode {ep+1}: Total Reward = {total_reward}")
    return results

def main():
    # Load environment and agent
    data = load_data(DATA_FILE)
    env = TradingEnvironment(data)
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n)
    
    # List all models for backtesting
    model_files = [f for f in os.listdir(MODELS_DIR) if f.endswith('.h5')]
    print("Found models:", model_files)
    
    for model_name in model_files:
        print(f"\nBacktesting model: {model_name}")
        load_model(agent, model_name)
        rewards = backtest(agent, env, episodes=5)
        print(f"Average Reward for {model_name}: {np.mean(rewards)}")

if __name__ == "__main__":
    main()