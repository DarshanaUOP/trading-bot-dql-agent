import numpy as np
import random
from collections import deque
from model import create_model
import tensorflow as tf

class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=50_000)  # increased from 2000
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_decay = 0.999   # slowed down from 0.995
        self.epsilon_min = 0.01
        self.batch_size = 32

        self.update_target_every = 10  # sync target network every N replays
        self.replay_counter = 0

        # Explicitly place model on GPU if available
        if tf.config.list_physical_devices('GPU'):
            print("GPU used")
            with tf.device('/GPU:0'):
                self.model = create_model(state_size, action_size)
                self.target_model = create_model(state_size, action_size)
        else:
            print("GPU NOT used")
            self.model = create_model(state_size, action_size)
            self.target_model = create_model(state_size, action_size)

        # Initialise target network with same weights
        self.update_target_network()

    def update_target_network(self):
        """Copy weights from main model to target model."""
        self.target_model.set_weights(self.model.get_weights())

    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        q_values = self.model.predict(state[np.newaxis], verbose=0)
        return np.argmax(q_values[0])

    def remember(self, s, a, r, s_, done):
        self.memory.append((s, a, r, s_, done))

    def replay(self, batch_size=32):
        if len(self.memory) < batch_size:
            return

        minibatch = random.sample(self.memory, batch_size)

        # Batch predict — avoids per-sample model calls (much faster)
        states      = np.array([s  for s, a, r, s_, d in minibatch])
        next_states = np.array([s_ for s, a, r, s_, d in minibatch])

        q_current = self.model.predict(states, verbose=0)
        q_next    = self.target_model.predict(next_states, verbose=0)  # target network

        # Q(s,a)=r+γmaxa′​Q(s′,a′)
        for i, (s, a, r, s_, done) in enumerate(minibatch):
            target = r if done else r + self.gamma * np.amax(q_next[i])
            q_current[i][a] = target

        # Train the model
        self.model.fit(states, q_current, epochs=1, verbose=0, batch_size=batch_size)

        # Periodically sync the target network
        self.replay_counter += 1
        if self.replay_counter % self.update_target_every == 0:
            self.update_target_network()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay