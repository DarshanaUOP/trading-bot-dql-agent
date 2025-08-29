from data_loader import load_data
from trade_environment import TradingEnvironment
from agent import DQNAgent
from tqdm import trange , tqdm
# from wallet import Wallet
# from utills import Utills
from constant import Constants

DATA_FILE = "../dataset/calculated-data/set2/BTC-USD-calculated.csv"
EPISODES = 100 # Number of episodes for training

def main():
    data = load_data(DATA_FILE)
    env = TradingEnvironment(data)
    state_size = env.get_state().shape[0]
    action_size = 3  # HOLD, BUY, SELL
    agent = DQNAgent(state_size, action_size)
    
    print("Starting training...")
    for episode in trange(1, EPISODES + 1, desc="Training Progress", dynamic_ncols=True):
        state = env.reset()
        done = False
        total_reward = 0
        
        while not done:
            action = agent.act(state)

            # avoid sell or hold without assets available
            if (action == 0 or action == 2) and env.wallet.get_balance(Constants.BTC) == 0:
                action = 1
            elif (action == 1) and env.wallet.get_balance(Constants.USD) == 0:
                action = 0
                # print("No USD available to buy")

            next_state, reward, done = env.step(action, episode)
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            
            if len(agent.memory) > agent.batch_size:
                agent.replay()

            # tqdm.write(f"Action : {action}, Reward: {reward} , Total Reward: {total_reward}, Done: {done}, Next State: {next_state}")

            if done:
                tqdm.write(f"Episode {episode}, Total Reward: {total_reward}, Epsilon: {agent.epsilon:.2f}")
                break
        
        if episode % 10 == 0:
            agent.model.save(f"model_episode_{episode}.h5") 
            
if __name__ == "__main__":
    main()