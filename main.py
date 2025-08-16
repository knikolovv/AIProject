import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque

GRID_SIZE = 5


def reset_environment():
    positions = [(x, y) for x in range(GRID_SIZE) for y in range(GRID_SIZE)]

    agent_pos, object_pos = random.sample(positions, 2)

    center_pos = (GRID_SIZE // 2, GRID_SIZE // 2)

    carrying = False

    return agent_pos, object_pos, center_pos, carrying


def move(agent_pos, action):
    x, y = agent_pos

    if action == 0:  # UP
        y = max(0, y - 1)
    elif action == 1:  # DOWN
        y = min(GRID_SIZE - 1, y + 1)
    elif action == 2:  # LEFT
        x = max(0, x - 1)
    elif action == 3:  # RIGHT
        x = min(GRID_SIZE - 1, x + 1)

    return (x, y)


def step(agent_pos, object_pos, carrying, action, center_pos):
    agent_pos = move(agent_pos, action)

    if agent_pos == object_pos and not carrying:
        carrying = True

    if carrying:
        object_pos = agent_pos

    done = False
    reward = -1
    if carrying and agent_pos == center_pos:
        done = True
        reward = 10

    return agent_pos, object_pos, carrying, reward, done


def render(agent_pos, object_pos, center_pos, carrying):
    for y in range(GRID_SIZE):
        row = ""
        for x in range(GRID_SIZE):
            pos = (x, y)

            if pos == agent_pos and carrying:
                row += "@ "  # agent carrying object
            elif pos == agent_pos:
                row += "A "  # agent
            elif pos == object_pos:
                row += "O "  # object
            elif pos == center_pos:
                row += "C "  # center
            else:
                row += ". "  # empty cell
        print(row)
    print()


def get_state_vector(agent_pos, object_pos, carrying):
    carrying_flag = 1 if carrying else 0

    state_list = [
        agent_pos[0],
        agent_pos[1],
        object_pos[0],
        object_pos[1],
        carrying_flag
    ]

    state_tensor = torch.tensor(state_list, dtype=torch.float32)

    return state_tensor


class QNetwork(nn.Module):
    def __init__(self, input_size=5, hidden_size=64, output_size=4):
        super(QNetwork, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden_size)

        self.fc2 = nn.Linear(hidden_size, hidden_size)

        self.out = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.out(x)
        return x


def select_action(state, net, epsilon=0.1):
    if random.random() < epsilon:
        return random.randint(0, 3)
    else:
        with torch.no_grad():
            q_values = net(state)
            return torch.argmax(q_values).item()


net = QNetwork()
optimizer = optim.Adam(net.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

gamma = 0.9
num_episodes = 1000
epsilon = 0.05

BUFFER_SIZE = 1000
BATCH_SIZE = 32
replay_buffer = deque(maxlen=BUFFER_SIZE)

for episode in range(num_episodes):
    agent_pos, object_pos, center_pos, carrying = reset_environment()
    done = False
    total_reward = 0

    while not done:
        state = get_state_vector(agent_pos, object_pos, carrying)
        action = select_action(state, net, epsilon)
        agent_pos, object_pos, carrying, reward, done = step(agent_pos, object_pos, carrying, action, center_pos)
        next_state = get_state_vector(agent_pos, object_pos, carrying)

        replay_buffer.append((state, action, reward, next_state, done))
        total_reward += reward

        if len(replay_buffer) >= BATCH_SIZE:
            batch = random.sample(replay_buffer, BATCH_SIZE)
            states, actions, rewards, next_states, dones = zip(*batch)

            states = torch.stack(states)
            next_states = torch.stack(next_states)
            actions = torch.tensor(actions, dtype=torch.long)
            rewards = torch.tensor(rewards, dtype=torch.float32)
            dones = torch.tensor(dones, dtype=torch.float32)

            with torch.no_grad():
                max_next_q_values = torch.max(net(next_states), dim=1)[0]
                target_q_values = rewards + gamma * max_next_q_values * (1 - dones)

            predicted_q_values = net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

            loss = loss_fn(predicted_q_values, target_q_values)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    print(f"Episode {episode + 1}, total reward: {total_reward}")