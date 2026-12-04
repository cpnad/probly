"""Evaluate and report a common immutable stage on the original paired scenarios."""
import argparse
import csv
import json
import os
from pathlib import Path

from scenario_selection.selection import (OUT,PILOT,ROOT,GROUPS,atomic_json,common,folder,paths,torch,np,
                  DQNEnsemble,ProblyUncertaintyEstimator,RandomizedBallCatch)
from scenario_selection.evaluation_scenarios import scenarios
from dataclasses import asdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CONDITIONS=('nominal','familiar','unseen')
COLORS=('#1464a0','#803caa')
METRICS=('caught','reward','length','early_uncertainty','velocity_change','action_switch_rate')


def rollouts(out,step,n):
    cases=scenarios(n,17830000)
    env=RandomizedBallCatch()
    estimator=ProblyUncertaintyEstimator()
    rows=[]
    for group in GROUPS:
        ensemble=DQNEnsemble.from_checkpoints(paths(group,step,out))
        for condition,i,release,physics,seed in cases:
            obs,_=env.reset(seed=seed,options=dict(release=release,physics=physics))
            early,vel,actions=[],[],[]
            reward=0.
            while True:
                q=ensemble.q_values(obs)
                if len(early)<5: early.append(float(estimator.estimate(q).epistemic))
                action=int(q.mean(0).argmax())
                obs,r,t,u,info=env.step(action)
                actions.append(action)
                vel.append(env.data.qvel[:4].copy())
                reward+=r
                if t or u: break
            rows.append(dict(group=group,condition=condition,scenario=i,seed=seed,
                release=json.dumps(release.tolist()),physics=json.dumps(asdict(physics)),
                caught=int(info['caught']),length=len(actions),reward=reward,
                early_uncertainty=np.mean(early),
                velocity_change=np.linalg.norm(np.diff(vel,axis=0),axis=1).mean() if len(vel)>1 else 0.,
                action_switch_rate=np.mean(np.diff(actions)!=0) if len(actions)>1 else 0.))
    env.close()
    return rows


def summarize(rows):
    result={}
    for c in CONDITIONS:
        groups=[[r for r in rows if r['condition']==c and r['group']==g] for g in GROUPS]
        assert [r['seed'] for r in groups[0]]==[r['seed'] for r in groups[1]]
        entry=result[c]={}
        for g,rs in zip(GROUPS,groups):
            entry[g]={k:float(np.mean([r[k] for r in rs])) for k in METRICS}
            entry[g].update(n=len(rs),catches=sum(r['caught'] for r in rs))
        n=len(groups[0])
        indices=np.random.default_rng(831).integers(n,size=(3000,n))
        entry['paired']={}
        for k in METRICS:
            delta=np.array([b[k]-a[k] for a,b in zip(*groups)])
            entry['paired'][k]=dict(difference=float(delta.mean()),ci95=np.quantile(delta[indices].mean(1),[.025,.975]).tolist())
    return result


def accounting(out,g,s):
    records=[json.loads((folder(out,g,m)/f'account_{s}.json').read_text()) for m in range(3)]
    return {k:sum(r[k] for r in records) for k in records[0] if not k.startswith('mean_')}


def report(out,step):
    steps=[s for s in common(out) if s<=step and (out/f'evaluation_{s}/summary.json').exists()]
    history=[json.loads((out/f'evaluation_{s}/summary.json').read_text()) for s in steps]
    budgets={g:[accounting(out,g,s) for s in steps] for g in GROUPS}
    dest=out/f'evaluation_{step}'
    def finish(fig,name):
        fig.tight_layout()
        fig.savefig(dest/(name+'.png'),dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,k,label in zip(axes,('caught','early_uncertainty'),('Catch rate','Early epistemic uncertainty')):
        for j,(g,col) in enumerate(zip(GROUPS,COLORS)):
            ax.bar(np.arange(3)+(j-.5)*.37,[history[-1][c][g][k] for c in CONDITIONS],.37,color=col,label=g,hatch='//' if j else '')
        ax.set_xticks(range(3),CONDITIONS)
        ax.set_ylabel(label)
        if k=='caught': ax.set_ylim(0,1)
        ax.legend()
    fig.suptitle(f'Held-out evaluation · {step:,} training transitions per DQN')
    finish(fig,'conditions')
    for axis_key,xlabel,name in [('member','Training transitions per DQN','learning_curves'),
            ('training','Group training transitions','training_budget'),('total','Group training + probe transitions','simulation_budget'),
            ('seconds','Group active training hours','training_time'),('uncertainty','Training transitions per DQN','epistemic_history')]:
        fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
        for ax,c in zip(axes,CONDITIONS):
            for j,(g,col) in enumerate(zip(GROUPS,COLORS)):
                x=steps if axis_key in ('member','uncertainty') else [r[axis_key]/(3600 if axis_key=='seconds' else 1) for r in budgets[g]]
                y=[h[c][g]['early_uncertainty' if axis_key=='uncertainty' else 'caught'] for h in history]
                ax.plot(x,y,'s--' if j else 'o-',color=col,label=g,markersize=4)
            ax.set_title(c.capitalize())
            if axis_key!='uncertainty': ax.set_ylim(-.02,1.02)
            ax.ticklabel_format(axis='x',style='sci',scilimits=(0,5))
        axes[0].set_ylabel('Early epistemic uncertainty' if axis_key=='uncertainty' else 'Catch rate')
        axes[-1].legend()
        fig.supxlabel(xlabel)
        finish(fig,name)
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for ax,(k,label) in zip(axes.flat,[('generated','Candidates generated and probed'),('probes','Probe transitions'),('training','Learning transitions'),('total','Total simulator transitions'),('episodes','Completed episodes'),('updates','Gradient updates')]):
        for j,(g,col) in enumerate(zip(GROUPS,COLORS)):
            ax.plot(steps,[r[k] for r in budgets[g]],'s--' if j else 'o-',label=g,color=col,markersize=4)
        ax.set_title(label)
        ax.ticklabel_format(style='sci',scilimits=(0,5))
    axes.flat[-1].legend()
    fig.supxlabel('Training transitions per DQN')
    finish(fig,'consumption')
    lines=['# BallCatch · Matched scenario selection','',
        'Does selecting the most epistemically uncertain scenario improve held-out catches relative to uniform selection?',
        '',f'Evaluated common stage **{step:,} transitions per DQN**. Full target 750,000 per member (4,500,000 total).',
        '', 'The previous comparison offered one candidate to random selection and eight to uncertainty-guided selection. Here both groups probe all eight for up to 16 greedy mean-Q decisions. Batch specifications match by member, stage and round. Episode lengths can produce unmatched trailing rounds. Both groups use the same DQN configuration, reward, physics, learning budget and held-out cases.',
        '', 'Each of the six agents was constructed from scratch. Paired online and target weights matched, three member seeds differed, Adam and replay were empty, counters were zero and epsilon was 1. No previous trained checkpoint was used. The frozen ensembles started random and refresh from their own group every stage. Initial disagreement can reflect random initialization.',
        '', '|Group|DQN|Learning|Candidates generated / probed|Probe steps|Total steps|Updates|Episodes|Active hours|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g in GROUPS:
        for m in range(3):
            r=json.loads((folder(out,g,m)/f'account_{step}.json').read_text())
            lines.append(f"|{g}|{m}|{r['training']:,}|{r['generated']:,} / {r['probed']:,}|{r['probes']:,}|{r['total']:,}|{r['updates']:,}|{r['episodes']:,}|{r['seconds']/3600:.3f}|")
    lines+=['','Active hours include probing and learning. Evaluation and checkpoint I/O are excluded. Initial observations cost zero simulator transitions.',
        '', '|Physics|Group|Catches|Rate|Reward|Length|Early epistemic|Velocity change|Switch rate|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in CONDITIONS:
        for g in GROUPS:
            r=history[-1][c][g]
            lines.append(f"|{c}|{g}|{r['catches']}/{r['n']}|"+'|'.join(f'{r[k]:.4g}' for k in METRICS)+'|')
    lines+=['','### Paired catch-rate differences','']
    for c in CONDITIONS:
        d=history[-1][c]['paired']['caught']
        lo,hi=d['ci95']
        lines.append(f"- {c.capitalize()} · uncertainty-guided minus random selection {100*d['difference']:+.1f} percentage points (paired bootstrap 95% interval {100*lo:+.1f} to {100*hi:+.1f}).")
    lines+=['','At step zero both policies have identical weights.' if step==0 else 'Positive differences favor guided selection on these cases. Intervals spanning zero accommodate either direction.',
            'Intervals resample paired scenarios within physics condition. One ensemble per method leaves training-seed variability unmeasured. Repeated evaluations reuse the held-out scenarios.',
            '',f'![Held-out learning curves](evaluation_{step}/learning_curves.png)','',
            f'[All figures, raw paired episodes and metric intervals](evaluation_{step}/)','',
            'Generated training outputs are stored separately from published results.']
    tmp=out/'morning.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    os.replace(tmp,out/'morning.md')


def evaluate(out,step):
    dest=out/f'evaluation_{step}'
    dest.mkdir(exist_ok=True)
    if not (dest/'summary.json').exists():
        rows=rollouts(out,step,2 if out==PILOT else 100)
        with (dest/'episodes.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        atomic_json(dest/'summary.json',summarize(rows))
    # Historical completed reports can be reused on restart.
    if not (dest/'consumption.png').exists() or not (out/'morning.md').exists():
        report(out,step)
    print('evaluated common stage',step,flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description="Evaluate published checkpoints on paired scenarios")
    p.add_argument('--episodes', type=int, default=100, help='scenarios per condition')
    p.add_argument('--output', type=Path, default=ROOT / 'outputs/evaluation')
    a = p.parse_args()
    if a.episodes < 1:
        p.error('episodes must be positive')
    a.output.mkdir(parents=True, exist_ok=True)
    if (a.output / 'summary.json').exists() or (a.output / 'episodes.csv').exists():
        p.error('output already contains evaluation results; choose a fresh directory')
    torch.set_num_threads(1)
    rows = rollouts(ROOT / 'checkpoints', 750000, a.episodes)
    with (a.output / 'episodes.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    atomic_json(a.output / 'summary.json', summarize(rows))
    print('Evaluation written to', a.output)
