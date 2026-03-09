# agent.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import matplotlib.pyplot as plt
import pygame
import time
# FIX: Import os to check for file existence
import os 
from catch_bro import CatchBroEnv
from model import DQN, save_model, load_model

# ---------------- REPLAY BUFFER ----------------
class ReplayBuffer:
    def __init__(self, max_size=5000):
        self.buffer = deque(maxlen=max_size)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        states = torch.tensor(np.array(states), dtype=torch.float32)
        actions = torch.tensor(actions, dtype=torch.int64)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32)
        dones = torch.tensor(dones, dtype=torch.float32)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)

# ---------------- AGENT ----------------
class DQNAgent:
    def __init__(self, state_size=2, action_size=4, lr=1e-3, gamma=0.99,
                 epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995, load_path=None):
        self.state_size = state_size
        self.action_size = action_size
        self.model = DQN(state_size, action_size)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.memory = ReplayBuffer()

        if load_path:
            load_model(self.model, load_path)
            self.epsilon = self.epsilon_min  # Continue training from existing model

    def select_action(self, state):
        # Epsilon-greedy: if trained model loaded, epsilon is low -> mostly best moves
        if random.random() < self.epsilon:
            return random.randint(0, self.action_size-1)
        state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model(state)
        return torch.argmax(q_values).item()

    def train_step(self, batch_size=64):
        if len(self.memory) < batch_size:
            return

        states, actions, rewards, next_states, dones = self.memory.sample(batch_size)
        q_values = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next = self.model(next_states).max(1)[0]
            q_target = rewards + self.gamma * q_next * (1 - dones)

        loss = nn.MSELoss()(q_values, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

# ---------------- RENDER HELPER ----------------
def render_game(env, agent=None, fps=5, font_size=36):
    pygame.init()
    screen = pygame.display.set_mode((env.grid_size*50, env.grid_size*50))
    pygame.display.set_caption("Catch Bro")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, font_size)
    running = True
    state = env.reset()
    state_norm = state / (env.grid_size-1)

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running=False

        # Agent action if provided
        if agent:
            action = agent.select_action(state_norm)
            next_state, reward, done, _ = env.step(action)
            state_norm = next_state / (env.grid_size-1)
            if agent:
                agent.memory.add(state_norm, action, reward, next_state, done)
        else:
            # Manual control
            keys = pygame.key.get_pressed()
            if keys[pygame.K_UP]: next_state, _, _, _ = env.step(0)
            if keys[pygame.K_DOWN]: next_state, _, _, _ = env.step(1)
            if keys[pygame.K_LEFT]: next_state, _, _, _ = env.step(2)
            if keys[pygame.K_RIGHT]: next_state, _, _, _ = env.step(3)

        # Draw everything
        screen.fill((0,0,0))
        for x in range(0, env.grid_size*50, 50):
            pygame.draw.line(screen, (50,50,50), (x,0),(x,env.grid_size*50))
        for y in range(0, env.grid_size*50, 50):
            pygame.draw.line(screen, (50,50,50), (0,y),(env.grid_size*50,y))
        pygame.draw.rect(screen, (0,255,0), (env.player[0]*50, env.player[1]*50, 50, 50))
        pygame.draw.rect(screen, (255,0,0), (env.bro[0]*50, env.bro[1]*50, 50, 50))
        score_text = font.render(f"Score: {env.score}", True, (255,255,255))
        screen.blit(score_text, (10,10))
        pygame.display.flip()
        clock.tick(fps)
        if agent and env.done:
            state = env.reset()
            state_norm = state / (env.grid_size-1)

    pygame.quit()

# ---------------- TRAIN ----------------
def train(episodes=500, max_steps=50, save_path="dqn_catchbro.pth"):
    env = CatchBroEnv()
    
    # FIX: Check if model exists before attempting to load
    load_path = save_path if os.path.exists(save_path) else None
    agent = DQNAgent(load_path=load_path)
    
    scores = []

    # Live plot
    plt.ion()
    fig, ax = plt.subplots()
    ax.set_xlabel("Episode")
    ax.set_ylabel("Score")
    ax.set_title("Training Progress")

    pygame.init()
    screen = pygame.display.set_mode((env.grid_size*50, env.grid_size*50))
    pygame.display.set_caption("Catch Bro - Training")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 36)

    for ep in range(1, episodes+1):
        state = env.reset()
        state_norm = state / (env.grid_size-1)
        total_reward = 0

        for step in range(max_steps):
            # Pygame events to keep window responsive
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return

            action = agent.select_action(state_norm)
            next_state, reward, done, _ = env.step(action)
            next_state_norm = next_state / (env.grid_size-1)
            agent.memory.add(state_norm, action, reward, next_state_norm, done)
            agent.train_step()
            state_norm = next_state_norm
            total_reward += reward

            # Draw game
            screen.fill((0,0,0))
            for x in range(0, env.grid_size*50, 50):
                pygame.draw.line(screen, (50,50,50), (x,0),(x,env.grid_size*50))
            for y in range(0, env.grid_size*50, 50):
                pygame.draw.line(screen, (50,50,50), (0,y),(env.grid_size*50,y))
            pygame.draw.rect(screen, (0,255,0), (env.player[0]*50, env.player[1]*50, 50, 50))
            pygame.draw.rect(screen, (255,0,0), (env.bro[0]*50, env.bro[1]*50, 50, 50))
            score_text = font.render(f"Score: {env.score}", True, (255,255,255))
            screen.blit(score_text, (10,10))
            pygame.display.flip()
            clock.tick(10)

            if done:
                break

        scores.append(total_reward)

        # Live plot update
        ax.clear()
        ax.set_xlabel("Episode")
        ax.set_ylabel("Score")
        ax.set_title("Training Progress")
        ax.plot(scores, color="blue")
        plt.pause(0.01)

        if ep % 50 == 0:
            save_model(agent.model, save_path)

    save_model(agent.model, save_path)
    plt.ioff()
    plt.show()
    pygame.quit()

# ---------------- EVAL ----------------
def evaluate(save_path="dqn_catchbro.pth"):
    env = CatchBroEnv()
    # Note: evaluate() still requires the model to exist to load it
    agent = DQNAgent(load_path=save_path)
    render_game(env, agent=agent, fps=5)

# ---------------- MAIN ----------------
if __name__=="__main__":
    mode = input("Enter mode (train / eval): ").strip().lower()
    if mode == "train":
        train(episodes=500, max_steps=50)
    elif mode == "eval":
        evaluate()
    else:
        print("Invalid mode")