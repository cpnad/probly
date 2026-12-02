"""Watch a saved probly Q ensemble in the original 3v3 simulator."""
import argparse
from pathlib import Path
import time
import numpy as np
import torch
from train_probly import Agent, ACTIONS
from train_three_vs_three import ShotEnv

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('--episodes',type=int,default=3)
    p.add_argument('--seed',type=int,default=9000000)
    p.add_argument('--headless',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    checkpoint=torch.load(args.model,map_location='cpu',weights_only=True)
    agent=Agent(checkpoint['variant'],checkpoint['config']['seed'])
    assert np.allclose(checkpoint['actions'],ACTIONS)
    for member,state in zip(agent.members,checkpoint['members']): member.load_state_dict(state)
    env=ShotEnv(gui=not args.headless)
    try:
        for episode in range(args.episodes):
            obs,_=env.reset(seed=args.seed+episode)
            done=False
            while not done:
                q,sigma=agent.values(obs)
                a=int(q.argmax())
                print(f'action={a}, Q={q[a]:.3f}, uncertainty={sigma[a]:.3f}',flush=True)
                obs,r,done,_,info=env.step(ACTIONS[a])
            print(f'FINAL SCORE {r:+.0f}; {info}',flush=True)
            if not args.headless: time.sleep(2)
    finally: env.close()

if __name__=='__main__': main()
