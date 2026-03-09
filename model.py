# model.py
import torch
import torch.nn as nn

class DQN(nn.Module):
    def __init__(self, state_size=2, action_size=4):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

def save_model(model, path="dqn_catchbro.pth"):
    torch.save(model.state_dict(), path)
    print(f"Model saved at {path}")

def load_model(model, path="dqn_catchbro.pth"):
    model.load_state_dict(torch.load(path))
    model.eval()
    print(f"Model loaded from {path}")
    return model
