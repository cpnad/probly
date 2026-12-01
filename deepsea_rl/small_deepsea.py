import torch
import torch.nn as nn
from bsuite.environments.deep_sea import DeepSea

env = DeepSea(size=5, deterministic=True, randomize_actions= True, mapping_seed=42)#sollte mapping seed immer gleich lassen sonst liegt der befehl für den mve wo anders

n_obs = env.observation_spec().shape[0] * env.observation_spec().shape[1]  # 25
n_actions = env.action_spec().num_values                                   # 2

ts = env.reset()
total = 0.0
while not ts.last():
    x = torch.as_tensor(ts.observation).flatten().unsqueeze(0)  # shape: (1, 25)
    action = int(torch.randint(0, n_actions, ()))  # random action , nachher dann mein dqn
    ts = env.step(action)
    total += ts.reward
print("Return: ", total)