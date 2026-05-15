import numpy as np
import random
from collections import deque
from model import create_model
import tensorflow as tf


class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size  = state_size
        self.action_size = action_size

        self.memory     = deque(maxlen=50_000)
        self.gamma      = 0.95       # discount factor

        # Epsilon is now driven by episode-level decay in main_trainer.
        # These are kept for compatibility / manual override.
        self.epsilon      = 1.0
        self.epsilon_min  = 0.01

        self.batch_size          = 64    # raised from 32 — more stable gradients
        self.update_target_every = 10    # sync target network every N replays
        self.replay_counter      = 0

        # Place models on GPU if available
        if tf.config.list_physical_devices('GPU'):
            print("GPU available — using /GPU:0")
            with tf.device('/GPU:0'):
                self.model        = create_model(state_size, action_size)
                self.target_model = create_model(state_size, action_size)
        else:
            print("No GPU found — using CPU")
            self.model        = create_model(state_size, action_size)
            self.target_model = create_model(state_size, action_size)

        self.update_target_network()

    def update_target_network(self):
        """Hard copy weights from online model → target model."""
        self.target_model.set_weights(self.model.get_weights())

    def act(self, state):
        """Epsilon-greedy action selection."""
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        q_values = self.model.predict(state[np.newaxis], verbose=0)
        return int(np.argmax(q_values[0]))

    def remember(self, s, a, r, s_, done):
        self.memory.append((s, a, r, s_, done))

    def replay(self):
        """Sample a minibatch and update the online network."""
        if len(self.memory) < self.batch_size:
            return

        minibatch = random.sample(self.memory, self.batch_size)

        states      = np.array([s  for s, a, r, s_, d in minibatch], dtype=np.float32)
        next_states = np.array([s_ for s, a, r, s_, d in minibatch], dtype=np.float32)

        q_current = self.model.predict(states,      verbose=0)
        q_next    = self.target_model.predict(next_states, verbose=0)   # stable targets

        # Bellman update:  Q(s,a) = r + γ · max_a' Q_target(s', a')
        for i, (s, a, r, s_, done) in enumerate(minibatch):
            target = r if done else r + self.gamma * np.amax(q_next[i])
            q_current[i][a] = target

        self.model.fit(states, q_current, epochs=1, verbose=0,
                       batch_size=self.batch_size)

        # Periodically hard-sync target network
        self.replay_counter += 1
        if self.replay_counter % self.update_target_every == 0:
            self.update_target_network()

        # NOTE: per-step epsilon decay removed.
        # Epsilon is now managed episode-by-episode in main_trainer.py
        # for a predictable, length-independent exploration schedule.