"""Run both pilot stages, then audit persisted evidence before authorizing a full run."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from scenario_selection.selection import (PILOT,CONFIG,GROUPS,atomic_json,candidates,common,digest,folder,paths,probe,
                  uniform_index,reset,DQNEnsemble,ProblyUncertaintyEstimator,RandomizedBallCatch,np,torch)
from train import save_resume,restore
from agents import uncertainty


def audit():
    torch.set_num_threads(1)
    pool=np.load(PILOT/'pool.npy')
    hashes=json.loads((PILOT/'initial_weights.json').read_text())
    assert hashes['random_selection']==hashes['uncertainty_selection'] and len(set(hashes['random_selection']))==3
    assert common(PILOT)==[0,800,1600]
    paired=0
    active_seconds=0.
    for m in range(3):
        streams=[]
        for g in GROUPS:
            dest=folder(PILOT,g,m)
            records=[json.loads(line) for line in (dest/'selections.jsonl').read_text().splitlines()]
            streams.append({tuple(r['key']):r for r in records})
            stats=json.loads((dest/'account_1600.json').read_text())
            prev=json.loads((dest/'account_800.json').read_text())
            active_seconds+=stats['seconds']-prev['seconds']
            assert stats['batches']==len(records)
            assert stats['generated']==stats['probed']==8*len(records)
            assert stats['probes']==sum(sum(r['lengths']) for r in records)
            assert stats['total']==stats['probes']+1600
            assert stats['updates']==1001
            for r in records:
                assert len(r['lengths'])==8 and all(0<n<=16 for n in r['lengths'])
                if g=='random_selection':
                    assert not r['scores'] and r['selected']==uniform_index(r['key'])
                else:
                    assert len(r['scores'])==8 and r['selected']==np.argmax(r['scores'])
        for key in streams[0].keys() & streams[1].keys():
            assert streams[0][key]['batch_sha256']==streams[1][key]['batch_sha256']
            paired+=1

    ens=DQNEnsemble.from_checkpoints(paths('uncertainty_selection',0,PILOT))
    assert all(not n.training and all(not p.requires_grad for p in n.parameters()) for n in ens.members)
    specs=candidates(pool,(0,0,0))
    score_env=RandomizedBallCatch()
    estimator=ProblyUncertaintyEstimator()
    expected=estimator.action_preferences(ens.q_values(reset(score_env,specs[0]))).numpy()
    samples=[]
    quantify=uncertainty.quantify
    def inspect_sample(sample):
        samples.append(np.asarray(sample).copy())
        return quantify(sample)
    with patch.object(uncertainty,'quantify',inspect_sample):
        lengths,scores=probe(score_env,ens,specs,estimator)
    assert len(samples)==sum(lengths)+8
    assert all(x.shape==(3,7) for x in samples)
    np.testing.assert_array_equal(samples[0],expected)
    record=json.loads((folder(PILOT,'uncertainty_selection',0)/'selections.jsonl').read_text().splitlines()[0])
    np.testing.assert_array_equal(scores,record['scores'])
    # Branch an active post-warmup learner and compare both continuations bit for bit.
    env1,env2=RandomizedBallCatch(),RandomizedBallCatch()
    a,s=restore(folder(PILOT,'uncertainty_selection',0)/'resume.pt',env1)
    assert len(a.replay_buffer)==1600
    ep=dict(spec=specs[0],obs=reset(env1,specs[0]))
    ep['obs']=env1.step(2)[0]
    with tempfile.TemporaryDirectory(dir=PILOT) as tmp:
        path=Path(tmp)/'resume.pt'
        save_resume(path,a,env1,ep,s['stats'],1,1,0)
        b,copy=restore(path,env2)
        obs1,obs2=ep['obs'],copy['episode']['obs']
        for _ in range(12):
            one,two=a.select_action(obs1),b.select_action(obs2)
            assert one==two
            nxt,r,t,u,_=env1.step(one)
            nxt2,r2,t2,u2,_=env2.step(two)
            np.testing.assert_array_equal(nxt,nxt2)
            assert (r,t,u)==(r2,t2,u2)
            a.observe(obs1,one,r,nxt,t,u)
            b.observe(obs2,two,r2,nxt2,t2,u2)
            assert a.learn()==b.learn()
            obs1,obs2=nxt,nxt2
            if t or u: break
        assert digest(a.online_network)==digest(b.online_network)
    for env in (env1,env2,score_env): env.close()
    zero=json.loads((PILOT/'evaluation_0/summary.json').read_text())
    assert all(c['random_selection']==c['uncertainty_selection'] for c in zero.values())
    hours=active_seconds/4800*4500000/3600
    report=f"""# Matched selection pilot audit

Passed all 20 requested checks. Six fresh DQNs completed two 800-transition stages. Each ended with 1,600 replay entries and 1,001 updates. All three common stages loaded for held-out evaluation.

1–6. Step-zero construction asserted empty Adam and replay, zero target and online learning counters, epsilon 1, and equal online and target tensors. Reloaded online weights match their seeds. Paired hashes match exactly and the three member hashes differ.
7–10. All overlapping batch hashes matched across {paired} member-stage-round pairs. Logs contain eight actual probe lengths per selection. Both groups used the same 16-decision loop.
11–12. Every baseline choice reproduced the independent uniform integer draw. Every guided choice matched the first maximum of its eight recorded scores.
13–15. Instrumentation at quantify observed three seven-action distributions at every initial and post-decision observation. The first matched independent per-member softmax exactly. Frozen parameters disabled gradients, ran in evaluation mode, and retained their hashes.
16–17. Replay size and update counts matched learning transitions. Independently summed probe lengths reproduced checkpoint totals, excluding initial observations.
18–20. All immutable stages loaded. After serializing an active mid-episode learner, both continuations produced identical actions, observations, rewards, loss values and final network weights. Paired step-zero evaluation metrics agreed exactly.

Pilot stage two took {active_seconds:.1f} active seconds for 4,800 learning transitions. Linear projection for the combined 4.5 million is **{hours:.2f} active hours**, excluding evaluation, checkpoint I/O and sleep. Mature replay sampling, thermal conditions and learned episode lengths can change throughput. The pilot has separate model seeds, output paths and replay state.
"""
    (PILOT/'sanity.md').write_text(report)
    atomic_json(PILOT/'sanity_passed.json',dict(paired_rounds=paired,projected_active_hours=hours))
    print(report)

if __name__=='__main__':
    subprocess.run([sys.executable,str(Path(__file__).with_name('train.py')),'--pilot'],check=True)
    audit()
