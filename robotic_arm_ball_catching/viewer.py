"""Replay paired scenarios: 1 random selection, 2 uncertainty selection, N new, C physics condition."""
import argparse, queue, secrets, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent; sys.path.insert(0,str(ROOT))
import mujoco.viewer
import numpy as np
import torch
from agents import DQNEnsemble
from environment.ball_catching import sample_trajectory
from environment.physics_randomization import RandomizedBallCatch, Physics, sample_physics
from scenario_selection.selection import common, paths
from pathlib import Path
CHECKPOINTS = ROOT / "checkpoints"

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--step', type=int, default=750000); p.add_argument('--seed',type=int); p.add_argument('--slowdown',type=float,default=1.5); a=p.parse_args()
    stages=common(CHECKPOINTS); step=a.step
    if step not in stages: p.error(f'checkpoint must be common to all six members: {stages}')
    torch.set_num_threads(1); names=['random_selection','uncertainty_selection']; ensembles=[DQNEnsemble.from_checkpoints(paths(g,step,CHECKPOINTS)) for g in names]; env=RandomizedBallCatch(); keys=queue.SimpleQueue(); seed=a.seed if a.seed is not None else secrets.randbits(31); policy=0; condition=0
    print('1 random selection  2 uncertainty selection  N new scenario  C cycle nominal/familiar/unseen; switching replays scenario',flush=True)
    with mujoco.viewer.launch_passive(env.model,env.data,key_callback=keys.put,show_left_ui=False,show_right_ui=False) as viewer:
        with viewer.lock(): viewer.cam.lookat[:]=[0,0,.93]; viewer.cam.distance=3.5; viewer.cam.azimuth=125; viewer.cam.elevation=-16
        while viewer.is_running():
            rng=np.random.default_rng(seed); release=sample_trajectory(rng,'challenge'); physics=[lambda:Physics(),lambda:sample_physics(rng),lambda:Physics(friction=1.55,restitution=.52,observation_noise=.02,actuator_disturbance=.85)][condition]()
            with viewer.lock(): obs,_=env.reset(seed=seed,options={'release':release,'physics':physics})
            finished=False
            while viewer.is_running():
                try: key=keys.get_nowait()
                except queue.Empty: key=None
                if key in (49,50): policy=key-49; break
                if key in (78,110): seed+=1; break
                if key in (67,99): condition=(condition+1)%3; break
                if not finished:
                    action=int(ensembles[policy].select_action(obs))
                    with viewer.lock():
                        before=env.data.time; obs,_,term,trunc,info=env.step(action); dt=env.data.time-before
                    finished=term or trunc; outcome='caught' if info['caught'] else 'miss' if finished else 'contact' if info['intercepted'] else 'in flight'
                    viewer.set_texts((None,None,f"{names[policy]} | {['nominal','familiar','unseen'][condition]} | step {step} | seed {seed}\n{outcome}\n1-2 replay policy  N new  C condition",'')); viewer.sync(); time.sleep(max(.001,dt*a.slowdown))
                else: viewer.sync(); time.sleep(.03)
    env.close()
if __name__=='__main__': main()
