import os
import re
import glob
import random
import numpy as np
from data_loader import load_data
from trade_environment import TradingEnvironment
from agent import DQNAgent
from tqdm import trange, tqdm
from constant import Constants

DATA_FILE = "../dataset/calculated-data/set2/BTC-USD-calculated.csv"
EPISODES = 100           # Number of episodes for training
MODEL_DIR = "models"
MIN_REPLAY_SIZE = 500    # Don't train until memory has a decent buffer
CHECKPOINT_EVERY = 10   # Save a checkpoint every N episodes

def get_latest_checkpoint(model_dir):
    """Find the latest saved model and return (path, episode_num)"""
    models = glob.glob(os.path.join(model_dir, "model_episode_*.h5"))
    if not models:
        return None, 0
    models.sort(key=lambda x: int(re.search(r"model_episode_(\d+).h5", x).group(1)))
    latest_model = models[-1]
    latest_episode = int(re.search(r"model_episode_(\d+).h5", latest_model).group(1))
    return latest_model, latest_episode

def main():
    trade_asset = Constants.BTC
    data = load_data(DATA_FILE)
    env = TradingEnvironment(data)
    state_size = env.get_state().shape[0]
    action_size = 3  # HOLD, BUY, SELL

    # Ensure model directory exists
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Load latest checkpoint if available
    latest_model, start_episode = get_latest_checkpoint(MODEL_DIR)
    agent = DQNAgent(state_size, action_size)

    if latest_model:
        tqdm.write(f"Loading model from {latest_model} (resuming from episode {start_episode})")
        agent.model.load_weights(latest_model)
        agent.update_target_network()  # keep target network in sync after load
    else:
        tqdm.write("No previous model found, starting fresh...")
        start_episode = 0

    best_reward = float('-inf')
    tqdm.write("Starting training...")

    for episode in trange(start_episode + 1, EPISODES + 1, desc="Training Progress", dynamic_ncols=True):

        # Randomise start index — avoids overfitting to the beginning of the dataset.
        # Agent starts anywhere within the first 25 % of the data so it still sees
        # a meaningful run-length before the data ends.
        max_start = max(0, len(data) // 4)
        start_idx = random.randint(0, max_start)
        state = env.reset(start_index=start_idx)

        done = False
        total_reward = 0
        total_profit = 0

        while not done:
            action = agent.act(state)

            # Avoid sell/hold without assets, and buy without funds
            if (action == 0 or action == 2) and env.wallet.get_balance(trade_asset) == 0:
                action = 1
            elif action == 1 and env.wallet.get_balance(Constants.USD) == 0:
                action = 0

            next_state, reward, done = env.step(action, episode, trade_asset)

            # Calculate total profit
            total_profit += reward 

            current_price = env.data.iloc[env.step_index]['Open']
            asset_balance = env.wallet.get_balance(trade_asset)

            # --- Unrealised PnL nudge (normalised) ---
            if asset_balance > 0 and env.dca > 0:
                unrealized_pct = (current_price - env.dca) / env.dca
                reward += 0.005 * unrealized_pct  # small, bounded signal

            # --- Context-aware HOLD penalty ---
            if action == 0:
                if asset_balance > 0 and env.dca > 0:
                    position_pct = (current_price - env.dca) / env.dca
                    reward -= 0.002 if position_pct < 0 else 0.0005
                else:
                    reward -= 0.001

            # --- Discourage buying far above DCA ---
            if action == 1 and env.dca > 0:
                price_vs_dca = (current_price - env.dca) / env.dca
                if price_vs_dca > 0.02:
                    reward -= 0.001 * price_vs_dca

            # --- Clip to prevent dominant signals ---
            reward = np.clip(reward, -1.0, 1.0)

            agent.remember(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward

            # Only start replaying once the buffer is large enough
            if len(agent.memory) > MIN_REPLAY_SIZE:
                agent.replay()

            if done:
                tqdm.write(
                    f"Episode {episode} | Start idx: {start_idx} | "
                    f"Total Reward: {total_reward:.4f} |Total Profit: {total_profit:.4f} | Epsilon: {agent.epsilon:.3f}"
                )
                break

        # Save best model
        if total_reward > best_reward:
            best_reward = total_reward
            best_path = os.path.join(MODEL_DIR, "model_best.h5")
            agent.model.save(best_path)
            tqdm.write(f"  ★ New best model saved (reward={best_reward:.4f})")

        # Save periodic checkpoint
        if episode % CHECKPOINT_EVERY == 0:
            save_path = os.path.join(MODEL_DIR, f"model_episode_{episode}.h5")
            agent.model.save(save_path)
            tqdm.write(f"  Checkpoint saved: {save_path}")

if __name__ == "__main__":
    main()