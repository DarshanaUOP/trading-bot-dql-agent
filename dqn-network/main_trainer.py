import os
import re
import glob
from data_loader import load_data
from trade_environment import TradingEnvironment
from agent import DQNAgent
from tqdm import trange, tqdm
from constant import Constants

DATA_FILE = "../dataset/calculated-data/set2/BTC-USD-calculated.csv"
EPISODES = 100  # Number of episodes for training
MODEL_DIR = "models"

def get_latest_checkpoint(model_dir):
    """Find the latest saved model and return (path, episode_num)"""
    models = glob.glob(os.path.join(model_dir, "model_episode_*.h5"))
    if not models:
        return None, 0
    # Extract episode number using regex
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
    else:
        tqdm.write("No previous model found, starting fresh...")
        start_episode = 0

    tqdm.write("Starting training...")

    for episode in trange(start_episode + 1, EPISODES + 1, desc="Training Progress", dynamic_ncols=True):
        state = env.reset()
        done = False
        total_reward = 0
        
        while not done:
            action = agent.act(state)

            # avoid sell or hold without assets available
            if (action == 0 or action == 2) and env.wallet.get_balance(trade_asset) == 0:
                action = 1
            elif (action == 1) and env.wallet.get_balance(Constants.USD) == 0:
                action = 0

            next_state, reward, done = env.step(action, episode, trade_asset)
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            
            if len(agent.memory) > agent.batch_size:
                agent.replay()

            if done:
                tqdm.write(f"Episode {episode}, Total Reward: {total_reward}, Epsilon: {agent.epsilon:.2f}")
                break

        # Save model after each iteration
        save_path = os.path.join(MODEL_DIR, f"model_episode_{episode}.h5")
        agent.model.save(save_path)
        tqdm.write(f"Saved model at {save_path}")

if __name__ == "__main__":
    main()
