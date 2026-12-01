import copy
import random
from collections import deque

import torch
import torch.nn as nn
from bsuite.environments.deep_sea import DeepSea


env = DeepSea(size=10, deterministic=True, randomize_actions= True, mapping_seed=42)#sollte mapping seed immer gleich lassen sonst liegt der befehl für den mve wo anders


n_obs = env.observation_spec().shape[0] * env.observation_spec().shape[1]  # size*size
n_actions = env.action_spec().num_values                                   # 2

q_net = nn.Sequential(nn.Linear(n_obs, 64), nn.ReLU(), nn.Linear(64, n_actions))
target_net = copy.deepcopy(q_net)
optimizer = torch.optim.Adam(q_net.parameters(), lr = 1e-3)
buffer = deque(maxlen=50_000)
gamma, batch_size = 0.99, 64
steps = 0

def to_x(ts):
    return torch.as_tensor(ts.observation).flatten() #(25,)

def train_step():
    s, a, r, s2, done = zip (*random.sample(buffer, batch_size))
    s, s2 = torch.stack(s), torch.stack(s2) #(B, 25)
    a= torch.tensor(a) #(B,)
    r= torch.tensor(r, dtype= torch.float32)
    done= torch.tensor(done, dtype=torch.float32)

    q = q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        target = r + gamma*(1-done)*target_net(s2).max(dim=1).values
    loss = nn.functional.mse_loss(q, target)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

for episode in range(1_000):
    eps = max(0.1, 1-episode/300) #Zufallsanteil 1.0-> 0.1
    ts = env.reset()
    while not ts.last():
        x=to_x(ts)
        if random.random() < eps:
            action = random.randrange(n_actions)
        else:
            with torch.no_grad():
                action = int (q_net(x).argmax())
        ts = env.step(action)
        buffer.append((x,action,ts.reward, to_x(ts), ts.last()))
        steps +=1
        if len(buffer) >= batch_size:
            train_step()
        if steps % 250 == 0:
            target_net.load_state_dict(q_net.state_dict())

#Test ohne zufall
ts, total = env.reset(), 0.0
while not ts.last():
    with torch.no_grad():
        ts = env.step(int(q_net(to_x(ts)).argmax()))
    total += ts.reward
print("Return: ", total)
