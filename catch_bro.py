# catch_bro.py
import random
import numpy as np

GRID_SIZE = 10

class CatchBroEnv:
    def __init__(self):
        self.grid_size = GRID_SIZE
        self.action_space = 4  # UP, DOWN, LEFT, RIGHT
        self.reset()

    def reset(self):
        self.player = [random.randint(0,self.grid_size-1),
                       random.randint(0,self.grid_size-1)]
        self.bro = [random.randint(0,self.grid_size-1),
                    random.randint(0,self.grid_size-1)]
        while self.player == self.bro:
            self.bro = [random.randint(0,self.grid_size-1),
                        random.randint(0,self.grid_size-1)]
        self.score = 0
        self.done = False
        return self.get_state()

    def get_state(self):
        return np.array([self.bro[0] - self.player[0],
                         self.bro[1] - self.player[1]], dtype=np.float32)

    def step(self, action):
        if self.done:
            return self.get_state(), 0, self.done, {}

        # Move player
        if action == 0: self.player[1] -= 1  # UP
        elif action == 1: self.player[1] += 1  # DOWN
        elif action == 2: self.player[0] -= 1  # LEFT
        elif action == 3: self.player[0] += 1  # RIGHT

        reward = 0

        # Hit wall -> DIE
        if self.player[0] < 0 or self.player[0] >= self.grid_size or \
           self.player[1] < 0 or self.player[1] >= self.grid_size:
            reward = -1
            self.done = True
            return self.get_state(), reward, self.done, {}

        # Catch bro
        if self.player == self.bro:
            reward = 1
            self.score += 1
            # Respawn bro
            self.bro = [random.randint(0,self.grid_size-1),
                        random.randint(0,self.grid_size-1)]
            while self.bro == self.player:
                self.bro = [random.randint(0,self.grid_size-1),
                            random.randint(0,self.grid_size-1)]

        return self.get_state(), reward, self.done, {}
