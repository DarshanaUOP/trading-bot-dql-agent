Here's a comprehensive breakdown of improvements to address overfitting and training quality across your stack:

---

## 1. Target Network (Most Critical Fix)

Your current `agent.replay()` trains against a moving target — the same model predicts both current Q-values and target Q-values. This causes instability and overfitting to recent samples.

**In `agent.py`**, add a separate target network:

```python
class DQNAgent:
    def __init__(self, state_size, action_size):
        ...
        self.target_model = create_model(state_size, action_size)
        self.update_target_every = 10  # sync every N replays
        self.replay_counter = 0
        self.update_target_network()

    def update_target_network(self):
        self.target_model.set_weights(self.model.get_weights())

    def replay(self, batch_size=32):
        if len(self.memory) < batch_size:
            return
        minibatch = random.sample(self.memory, batch_size)
        states = np.array([s for s, a, r, s_, d in minibatch])
        next_states = np.array([s_ for s, a, r, s_, d in minibatch])

        # Batch predict — much faster than looping
        q_current = self.model.predict(states, verbose=0)
        q_next = self.target_model.predict(next_states, verbose=0)  # <-- target network

        for i, (s, a, r, s_, done) in enumerate(minibatch):
            target = r if done else r + self.gamma * np.amax(q_next[i])
            q_current[i][a] = target

        self.model.fit(states, q_current, epochs=1, verbose=0, batch_size=batch_size)

        self.replay_counter += 1
        if self.replay_counter % self.update_target_every == 0:
            self.update_target_network()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
```

---

## 2. Replay Memory — Increase Size

`deque(maxlen=2000)` is too small for 100 episodes of trading data. The agent forgets early experiences fast, causing it to overfit to recent patterns.

```python
self.memory = deque(maxlen=50_000)  # or 100_000
```

Also delay training until memory has a decent buffer:

```python
# In main_trainer.py
MIN_REPLAY_SIZE = 500
if len(agent.memory) > MIN_REPLAY_SIZE:
    agent.replay()
```

---

## 3. Regularization in `model.py`

Add Dropout and L2 regularization to prevent the network from memorizing training sequences:

```python
from tensorflow.keras.layers import Dense, Input, Dropout
from tensorflow.keras.regularizers import l2

def create_model(input_dim, output_dim):
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(64, activation='relu', kernel_regularizer=l2(1e-4)),
        Dropout(0.2),
        Dense(64, activation='relu', kernel_regularizer=l2(1e-4)),
        Dropout(0.2),
        Dense(output_dim, activation='linear')
    ])
    model.compile(loss='mse', optimizer=Adam(learning_rate=0.001))
    return model
```

---

## 4. Reward Shaping in `main_trainer.py`

Your current reward is raw `trade_profit`, which is sparse and only non-zero on SELL. This makes the agent either overfit to selling frequently or go passive. Add shaping:

```python
# In main_trainer.py, inside the while loop after env.step()
next_state, reward, done = env.step(action, episode, trade_asset)

# Penalize holding large unrealized losses
btc_balance = env.wallet.get_balance(trade_asset)
if btc_balance > 0:
    current_price = env.data.iloc[env.step_index]['Open']
    unrealized_pnl = (current_price - env.dca) * btc_balance
    reward += 0.01 * unrealized_pnl  # small nudge

# Penalize excessive inaction (optional)
if action == 0:  # HOLD
    reward -= 0.001
```

---

## 5. Shuffle / Randomize Episode Start in `main_trainer.py`

Always starting from index 0 means the agent overfits to the beginning of your dataset. Randomize the start:

```python
# In TradingEnvironment.reset(), add optional start_index param
def reset(self, start_index=0):
    self.step_index = start_index
    ...

# In main_trainer.py
import random
max_start = len(data) // 4  # start anywhere in first 25%
start_idx = random.randint(0, max_start)
state = env.reset(start_index=start_idx)
```

---

## 6. Save Best Model, Not Just Latest

Currently you save every episode, which can overwrite a great model with an overfit one:

```python
# In main_trainer.py
best_reward = float('-inf')

# Inside episode loop:
if total_reward > best_reward:
    best_reward = total_reward
    best_path = os.path.join(MODEL_DIR, "model_best.h5")
    agent.model.save(best_path)
    tqdm.write(f"New best model saved: reward={best_reward:.2f}")

# Still save periodic checkpoints every N episodes
if episode % 10 == 0:
    save_path = os.path.join(MODEL_DIR, f"model_episode_{episode}.h5")
    agent.model.save(save_path)
```

---

## 7. Epsilon Decay — Slow It Down

With `epsilon_decay = 0.995` over 100 episodes, the agent stops exploring too fast. At episode ~60 it's near-greedy. Consider:

```python
self.epsilon_decay = 0.999   # slower decay
# OR decay per episode, not per step, in main_trainer.py:
if agent.epsilon > agent.epsilon_min:
    agent.epsilon *= 0.99  # once per episode
```

---

## Summary Table

| Issue | Fix | Where |
|---|---|---|
| Unstable training | Target network | `agent.py` |
| Forgetting early experience | Larger replay buffer | `agent.py` |
| Overfitting network | Dropout + L2 | `model.py` |
| Sparse/biased rewards | Reward shaping | `main_trainer.py` |
| Dataset overfitting | Random start index | `trade_environment.py` + trainer |
| Overwriting good models | Save best + periodic | `main_trainer.py` |
| Too-greedy too-fast | Slower epsilon decay | `agent.py` |

The **target network** is by far the most impactful change — standard DQN without it tends to diverge or overfit heavily, especially on financial time-series data.