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

DATA_FILE        = "../dataset/calculated-data/set2/BTC-USD-calculated.csv"
EPISODES         = 100   # Total training episodes
MODEL_DIR        = "models"
MIN_REPLAY_SIZE  = 2000  # Raised: don't train on a tiny random-only buffer
CHECKPOINT_EVERY = 10    # Save checkpoint every N episodes
WARMUP_EPISODES  = 15    # Don't save best-model during pure-exploration warmup


def get_latest_checkpoint(model_dir):
    """Find the latest saved model and return (path, episode_num)."""
    models = glob.glob(os.path.join(model_dir, "model_episode_*.h5"))
    if not models:
        return None, 0
    models.sort(key=lambda x: int(re.search(r"model_episode_(\d+).h5", x).group(1)))
    latest_model   = models[-1]
    latest_episode = int(re.search(r"model_episode_(\d+).h5", latest_model).group(1))
    return latest_model, latest_episode


def compute_reward(profit, action, current_price, dca, asset_balance):
    """
    Single, clean reward function.

    Components
    ----------
    1. realised_reward  — profit on SELL, normalised by fixed trade cost.
    2. unrealised_reward — continuous PnL signal while holding a position.
    3. hold_penalty     — discourage idle holding (context-aware).
    4. buy_penalty      — discourage buying when price is already far above DCA.
    """

    # 1. Realised profit (only non-zero on SELL)
    #    Dividing by FIXED_TRADE_COST makes the reward scale-independent
    #    e.g.  $3 profit / $10 cost  →  +0.30
    realised_reward = profit / Constants.FIXED_TRADE_COST

    # 2. Unrealised PnL nudge — gives a signal on every step, not just sells
    unrealised_reward = 0.0
    if asset_balance > 0 and dca > 0:
        unrealized_pct    = (current_price - dca) / dca   # e.g.  +0.05 = 5% above DCA
        unrealised_reward = 0.01 * unrealized_pct          # small, bounded contribution

    # 3. HOLD penalty — context-aware
    hold_penalty = 0.0
    if action == 0:  # HOLD
        if asset_balance > 0 and dca > 0:
            position_pct = (current_price - dca) / dca
            # Harder penalty when holding a losing position
            hold_penalty = -0.002 if position_pct < 0 else -0.0005
        else:
            # Small penalty for sitting on cash too long
            hold_penalty = -0.001

    # 4. Discourage buying far above DCA (chasing the price)
    buy_penalty = 0.0
    if action == 1 and dca > 0:  # BUY
        price_vs_dca = (current_price - dca) / dca
        if price_vs_dca > 0.02:                       # more than 2 % above DCA
            buy_penalty = -0.001 * price_vs_dca

    reward = realised_reward + unrealised_reward + hold_penalty + buy_penalty

    # Clip to keep Q-value targets stable
    return float(np.clip(reward, -1.0, 1.0))


def main():
    trade_asset = Constants.BTC
    data        = load_data(DATA_FILE)
    env         = TradingEnvironment(data)
    state_size  = env.get_state(trade_asset).shape[0]   # auto-picks up the new btc_held feature
    action_size = 3                           # 0=HOLD  1=BUY  2=SELL

    os.makedirs(MODEL_DIR, exist_ok=True)

    # Resume from checkpoint if one exists
    latest_model, start_episode = get_latest_checkpoint(MODEL_DIR)
    agent = DQNAgent(state_size, action_size)

    if latest_model:
        tqdm.write(f"Resuming from {latest_model} (episode {start_episode})")
        agent.model.load_weights(latest_model)
        agent.update_target_network()
        # Restore epsilon to where it should be after start_episode episodes
        agent.epsilon = max(agent.epsilon_min, 1.0 - (start_episode / EPISODES) * 0.9)
    else:
        tqdm.write("No checkpoint found — starting fresh.")
        start_episode = 0

    best_reward = float('-inf')
    tqdm.write("Starting training…")

    for episode in trange(start_episode + 1, EPISODES + 1,
                          desc="Training Progress", dynamic_ncols=True):

        # Randomise start — agent sees different market regimes each episode
        max_start = max(0, len(data) // 4)
        start_idx = random.randint(0, max_start)
        state     = env.reset(start_index=start_idx,trade_asset=trade_asset)

        done         = False
        total_reward = 0.0
        total_profit = 0.0

        while not done:
            action = agent.act(state)

            # Hard-block invalid actions before they reach the environment
            if action in (0, 2) and env.wallet.get_balance(trade_asset) == 0:
                action = 1   # force BUY when holding nothing
            elif action == 1 and env.wallet.get_balance(Constants.USD) < Constants.FIXED_TRADE_COST:
                action = 0   # force HOLD when broke

            next_state, profit, done = env.step(action, episode, trade_asset)

            total_profit += profit

            # Price is read AFTER step() increments step_index
            current_price = env.data.iloc[env.step_index]['Open']
            asset_balance = env.wallet.get_balance(trade_asset)

            reward = compute_reward(profit, action, current_price, env.dca, asset_balance)

            agent.remember(state, action, reward, next_state, done)
            state         = next_state
            total_reward += reward

            # Only replay once the buffer has enough diverse experiences
            if len(agent.memory) > MIN_REPLAY_SIZE:
                agent.replay()

        # --- Episode-level epsilon decay ---
        # Decays linearly from 1.0 → 0.10 over all episodes regardless of episode length.
        # Remove per-step decay from agent.replay() if you switch to this fully.
        agent.epsilon = max(agent.epsilon_min, 1.0 - (episode / EPISODES) * 0.9)

        tqdm.write(
            f"Episode {episode:4d} | start={start_idx:5d} | "
            f"reward={total_reward:8.4f} | profit=${total_profit:8.4f} | "
            f"ε={agent.epsilon:.3f}"
        )

        # Save best model — skip warmup period where epsilon≈1 and results are random
        if episode > WARMUP_EPISODES and total_reward > best_reward:
            best_reward = total_reward
            best_path   = os.path.join(MODEL_DIR, "model_best.h5")
            agent.model.save(best_path)
            tqdm.write(f"  ★ New best saved  reward={best_reward:.4f}  profit=${total_profit:.4f}")

        # Periodic checkpoint
        if episode % CHECKPOINT_EVERY == 0:
            save_path = os.path.join(MODEL_DIR, f"model_episode_{episode}.h5")
            agent.model.save(save_path)
            tqdm.write(f"  ✔ Checkpoint: {save_path}")


if __name__ == "__main__":
    main()