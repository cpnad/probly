"""Serial, stage-matched fresh training with atomic resume and exclusive ownership."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import pickle
import platform
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from scenario_selection.selection import (OUT, PILOT, CONFIG, GROUPS, SEED, ROOT, atomic_json, candidates, digest,
                  folder, fresh, make_pool, paths, probe, reset, uniform_index, epsilon_index, scenario_epsilon_decay,
                  DQNEnsemble, ProblyUncertaintyEstimator, RandomizedBallCatch, diversity_index, np, torch)
from agents import Transition
from agents.variance import ProblyQVarianceEstimator
from scenario_selection.trajectory_sampling import geometry


def save_agent(agent, path):
    tmp = path.with_suffix('.part')
    agent.save(tmp)
    os.replace(tmp, path)


def initialize(out, stage_size, stages):
    pilot = out == PILOT
    hashes = {}
    manifest = out / 'config.json'
    config = dict(experiment=out.name, stages=stages, stage_size=stage_size, members=3,
                  init_seeds=[SEED+i+100*pilot for i in range(3)], schedule_seed=SEED,
                  pool_seed=13602026, pool_size=10000, dqn=asdict(CONFIG), horizon=16,
                  candidates=8, temperature=1., evaluation_seed=17830000, evaluation_n=2 if pilot else 100,
                  save_interval=350 if pilot else 5000, threads=1, python=platform.python_version(),
                  packages={k:importlib.metadata.version(k) for k in ('torch','numpy','mujoco','probly','gymnasium')})
    if manifest.exists():
        if json.loads(manifest.read_text()) != json.loads(json.dumps(config)):
            raise ValueError('Run configuration changed')
    else:
        if any(out.glob('*/member_*')): raise ValueError('Unidentified checkpoints')
        atomic_json(manifest, config)
    poolpath = out/'pool.npy'
    if not poolpath.exists():
        with (out/'pool.tmp').open('wb') as f:
            np.save(f, make_pool(config['pool_seed'], config['pool_size'])[0])
        os.replace(out/'pool.tmp',poolpath)
    for g in GROUPS:
        hashes[g] = []
        for m in range(3):
            dest = folder(out,g,m)
            dest.mkdir(parents=True,exist_ok=True)
            a = fresh(m,pilot)
            assert not len(a.replay_buffer) and not a.optimizer.state and a.epsilon == 1
            assert a.learning_updates == a.target_network.learning_updates == 0
            h = digest(a.online_network)
            assert digest(a.target_network.network) == h
            path = paths(g,0,out)[m]
            if not path.exists(): save_agent(a,path)
            saved = torch.load(path, weights_only=True)
            assert saved['epsilon']==1 and saved['learning_updates']==0 and not saved['optimizer']['state']
            for name,v in saved['online_network'].items():
                assert torch.equal(v,a.online_network.state_dict()[name])
            hashes[g].append(h)
            if not (dest/'account_0.json').exists(): atomic_json(dest/'account_0.json', counts())
    assert hashes['random_selection']==hashes['uncertainty_selection'] and len(set(hashes['random_selection']))==3
    atomic_json(out/'initial_weights.json',hashes)
    return np.load(poolpath)


def counts():
    return dict(training=0, probes=0, batches=0, generated=0, probed=0, episodes=0,
                completed_lengths=0, updates=0, seconds=0., total=0, probe_member_predictions=0,
                mean_episode_length=None, mean_probe_length=None)


def save_resume(path, agent, env, episode, stats, stage, round_id, offset):
    # Store replay tensors contiguously to avoid 200k small tensor archives.
    buf = agent.replay_buffer
    items = buf._transitions
    packed = (torch.stack([t.state for t in items]), torch.stack([t.next_state for t in items]),
              [(t.action,t.reward,t.terminated,t.truncated) for t in items])
    buf._transitions = []
    try:
        payload = dict(agent=agent, packed=packed, episode=episode, stats=stats, stage=stage,
                       round_id=round_id, offset=offset, torch_rng=torch.get_rng_state())
        if episode:
            payload['environment'] = (pickle.dumps(env.data), {k:getattr(env,k) for k in
                ('command','steps','held','intercepted','caught','distance','min_distance',
                 '_noise_rng','_actuator_rng','_np_random')})
        tmp = path.with_suffix('.part')
        torch.save(payload,tmp)
        os.replace(tmp,path)
    finally:
        buf._transitions = items


def restore(path, env):
    s = torch.load(path,weights_only=False)
    agent = s.pop('agent')
    x,y,meta = s.pop('packed')
    agent.replay_buffer._transitions = [Transition(a,act,r,b,t,u) for a,b,(act,r,t,u) in zip(x,y,meta,strict=True)]
    torch.set_rng_state(s.pop('torch_rng'))
    if s['episode']:
        reset(env,s['episode']['spec'])
        data, attrs = s.pop('environment')
        env.data = pickle.loads(data)
        env.cup,env.ball = env.data.body('cup'),env.data.body('ball')
        for k,v in attrs.items(): setattr(env,k,v)
    return agent,s


def train_member(out,g,m,stage,size,pool,ensemble,scenario_epsilon=0.5):
    dest = folder(out,g,m)
    target = (stage+1)*size
    final = paths(g,target,out)[m]
    if final.exists(): return
    resume = dest/'resume.pt'
    env, probe_env = RandomizedBallCatch(), RandomizedBallCatch()
    estimator = ProblyUncertaintyEstimator() if g in ('uncertainty_selection', 'epsilon_selection', 'epsilon_decay_selection', 'diversity_selection') else None
    if g == 'variance_selection':
        estimator = ProblyQVarianceEstimator()
    if resume.exists():
        a,s = restore(resume,env)
        stats, ep, offset = s['stats'],s['episode'],s['offset']
        round_id = s['round_id'] if stage==s['stage'] else 0
    else:
        a,stats,ep,offset,round_id = fresh(m,out==PILOT), counts(), None, 0, 0
    if g == 'diversity_selection':
        edges = np.quantile([geometry(p)[0] for p in pool], [.25, .5, .75])
        stats.setdefault('quartile_counts', [0, 0, 0, 0])
        stats.setdefault('quartile_counts_by_stage', {})
        stats['quartile_counts_by_stage'].setdefault(str(stage), [0, 0, 0, 0])
    assert stage*size <= stats['training'] <= target
    last = stats['training']
    timer = time.monotonic()
    frozen = [digest(n) for n in ensemble.members]
    with (dest/'selections.jsonl').open('a+b') as log:
        log.truncate(offset)
        log.seek(offset)
        while stats['training'] < target:
            if ep is None:
                key = (m,stage,round_id)
                specs = candidates(pool,key)
                if g == 'variance_selection':
                    probe_start = time.monotonic()
                lengths,scores = probe(probe_env,ensemble,specs,estimator)
                if g == 'variance_selection':
                    probe_seconds = time.monotonic() - probe_start
                if g == 'diversity_selection':
                    quartiles = np.searchsorted(edges, [geometry(spec['release'])[0] for spec in specs], side='right').tolist()
                    before = stats['quartile_counts'].copy()
                    chosen, eligible = diversity_index(quartiles, scores, before)
                    selected_quartile = quartiles[chosen]
                    stats['quartile_counts'][selected_quartile] += 1
                    stats['quartile_counts_by_stage'][str(stage)][selected_quartile] += 1
                elif g in ('epsilon_selection', 'epsilon_decay_selection'):
                    if g == 'epsilon_decay_selection':
                        scenario_epsilon = scenario_epsilon_decay(stats['training'])
                    chosen, random = epsilon_index(key, scores, scenario_epsilon)
                else:
                    chosen = int(np.argmax(scores)) if estimator else uniform_index(key)
                record = dict(key=key, batch_sha256=hashlib.sha256(json.dumps(specs).encode()).hexdigest(),
                              selected=chosen, lengths=lengths,scores=scores)
                if g in ('epsilon_selection', 'epsilon_decay_selection'):
                    record.update(scenario_epsilon=scenario_epsilon,
                                  decision='random' if random else 'uncertainty_guided',
                                  selected_uncertainty=scores[chosen], max_uncertainty=max(scores),
                                  selected_trajectory=specs[chosen]['release'],
                                  selected_physics=specs[chosen]['physics'])
                if g == 'diversity_selection':
                    record.update(candidate_quartiles=quartiles, quartile_counts_before=before,
                                  eligible_indices=eligible, selected_quartile=selected_quartile,
                                  global_argmax_eligible=int(np.argmax(scores)) in eligible, candidates=specs)
                if g == 'variance_selection':
                    record.update(scenario_epsilon=0.0, decision='variance_argmax',
                                  selected_index=specs[chosen]['index'],
                                  selected_angle=float(geometry(specs[chosen]['release'])[0]),
                                  selected_trajectory=specs[chosen]['release'],
                                  selected_physics=specs[chosen]['physics'],
                                  candidates=specs, probe_seconds=probe_seconds)
                    stats['variance_probe_seconds'] = stats.get('variance_probe_seconds', 0.) + probe_seconds
                log.write((json.dumps(record)+'\n').encode())
                ep = dict(spec=specs[chosen],obs=reset(env,specs[chosen]))
                round_id += 1
                stats['batches'] += 1
                stats['generated'] += len(specs)
                stats['probed'] += len(lengths)
                stats['probes'] += sum(lengths)
                stats['probe_member_predictions'] += 3*(sum(lengths)+len(scores))
            obs = ep['obs']
            action = a.select_action(obs)
            nxt,reward,t,u,_ = env.step(action)
            if not np.isfinite(nxt).all() or not np.isfinite(reward): raise FloatingPointError('transition')
            a.observe(obs,action,reward,nxt,t,u)
            loss = a.learn()
            if loss is not None and not np.isfinite(loss): raise FloatingPointError('loss')
            stats['training'] += 1
            ep['obs'] = nxt
            if t or u:
                stats['episodes'] += 1
                stats['completed_lengths'] += env.steps
                ep = None
            steps = stats['training']
            if steps-last >= (350 if out==PILOT else 5000) or steps==target:
                stats.update(updates=a.learning_updates,total=steps+stats['probes'],
                             mean_probe_length=stats['probes']/stats['probed'],
                             mean_episode_length=stats['completed_lengths']/max(1,stats['episodes']))
                assert len(a.replay_buffer)==min(steps,CONFIG.replay_capacity)
                assert a.learning_updates==max(0,steps-CONFIG.min_replay_size+1)
                stats['seconds'] += time.monotonic()-timer
                log.flush()
                save_resume(resume,a,env,ep,stats,stage,round_id,log.tell())
                atomic_json(dest/'progress.json',stats)
                print(g,m,'training',steps,'probe',stats['probes'],'updates',a.learning_updates,flush=True)
                timer,last = time.monotonic(),steps
    assert frozen==[digest(n) for n in ensemble.members]
    atomic_json(dest/f'account_{target}.json',stats)
    save_agent(a,final)
    env.close()
    probe_env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    out,size,n=(PILOT,800,2) if args.pilot else (OUT,50000,15)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not args.pilot and not (PILOT/'sanity_passed.json').exists():
            raise ValueError('Complete the pilot audit first')
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        pool=initialize(out,size,n)
        from evaluate import evaluate
        for stage in range(n+1):
            if stage:
                for m in range(3):
                    for g in GROUPS:
                        ensemble=DQNEnsemble.from_checkpoints(paths(g,(stage-1)*size,out))
                        train_member(out,g,m,stage-1,size,pool,ensemble)
            evaluate(out,stage*size)
        print('training and evaluation complete',flush=True)

if __name__=='__main__': main()
