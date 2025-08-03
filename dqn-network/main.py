from data_loader import load_data
from trade_environment import TradingEnvironment
from agent import DQNAgent

DATA_FILE = "../dataset/calculated-data/set2/BTC-USD-calculated.csv"
EPISODES = 100 # Number of episodes for training

def main():
    data = load_data(DATA_FILE)
    env = TradingEnvironment(data)
    state_size = env.get_state().shape[0]
    action_size = 3  # HOLD, BUY, SELL
    agent = DQNAgent(state_size, action_size)
    
    print("Starting training...")
    for episode in range(EPISODES):
        state = env.reset()
        done = False
        total_reward = 0
        
        while not done:
            action = agent.act(state)
            next_state, reward, done = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            
            if len(agent.memory) > agent.batch_size:
                agent.replay()
        
        print(f"Episode {episode + 1}/{EPISODES}, Total Reward: {total_reward}")
    
if __name__ == "__main__":
    main()