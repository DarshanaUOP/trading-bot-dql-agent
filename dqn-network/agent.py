import numpy as np
import random
from collections import deque
from model import create_model
import tensorflow as tf

class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=2000)
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01
        # self.model = create_model(state_size, action_size)
        self.batch_size = 32
        
        # Explicitly place model on GPU if available
        if tf.config.list_physical_devices('GPU'):
            print(f"GPU used")
            with tf.device('/GPU:0'):
                self.model = create_model(state_size, action_size)
        else:
            print(f"GPU NOT used")
            self.model = create_model(state_size, action_size)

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
        for s, a, r, s_, done in minibatch:
            target = r
            if not done:
                target += self.gamma * np.amax(self.model.predict(s_[np.newaxis], verbose=0)[0])
            target_f = self.model.predict(s[np.newaxis], verbose=0)
            target_f[0][a] = target
            self.model.fit(s[np.newaxis], target_f, epochs=1, verbose=0)

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
