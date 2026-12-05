"""Summarize logged selections and frozen-checkpoint counterfactual probes."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path('outputs/variance_shift_analysis'); x=np.load(OUT/'probe_data.npz'); conf=json.loads((OUT/'config.json').read_text()); steps=conf['steps'];n=conf['batches'];edges=conf['angle_edges'];angle=x['angles'].reshape(n,8); high=angle>=edges[2]
logs=list(csv.DictReader((OUT/'training_log_bands.csv').open())); fixed=list(csv.DictReader((OUT/'all_checkpoint_fixed_observations.csv').open())); match=list(csv.DictReader((OUT/'matched_probe_summary.csv').open()))

def lrow(stage,band):
 r=[z for z in logs if int(z['stage'])==stage and int(z['band'])==band]
 return dict(n=sum(int(z['candidate_n']) for z in r), mean=sum(float(z['mean_score'])*int(z['candidate_n']) for z in r)/sum(int(z['candidate_n']) for z in r), selected=sum(int(z['selected_n']) for z in r), decisions=sum(int(z['total_decisions']) for z in r))
def mrow(mode,step,band):return next(z for z in match if z['mode']==mode and int(z['step'])==step and int(z['band'])==band)
def frow(step):return next(z for z in fixed if int(z['step'])==step)
def chosen(mode,i,component=0):
 z=x[mode][i].reshape(n,8,6);return z[:,:,component].argmax(axis=1)
def rate(mode,i,component=0): return high[np.arange(n),chosen(mode,i,component)].mean()
def interval(mode,i,j):
 a=high[np.arange(n),chosen(mode,i)].astype(float);b=high[np.arange(n),chosen(mode,j)].astype(float);rng=np.random.default_rng(20261205);ix=rng.integers(n,size=(10000,n));return np.quantile((b-a)[ix].mean(axis=1),[.025,.975])
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]+['| '+' | '.join(map(str,row))+' |' for row in rows])

fig,ax=plt.subplots(3,1,figsize=(10,10),sharex=True,constrained_layout=True)
ss=np.arange(15)*50;ax[0].plot(ss,[100*lrow(i,4)['selected']/lrow(i,4)['decisions'] for i in range(15)],marker='o',label='Actual logged choices');ax[0].plot([int(r['step'])/1000 for r in fixed],[100*float(r['high_selection']) for r in fixed],marker='.',label='Fixed 100k observations, matched batches');ax[0].axhline(25,color='black',linestyle='--',linewidth=.8);ax[0].set_ylabel('High-angle selections (%)');ax[0].legend(fontsize=8)
for i in range(3):ax[1].plot([int(r['step'])/1000 for r in fixed],[float(r[f'mean_q_{i}']) for r in fixed],label=f'Member {i}')
ax[1].set_ylabel('Mean Q over actions');ax[1].legend(fontsize=8)
ax[2].plot([int(r['step'])/1000 for r in fixed],[float(r['offset_variance']) for r in fixed],label='Member Q-level variance');ax[2].plot([int(r['step'])/1000 for r in fixed],[float(r['relative_variance']) for r in fixed],label='Action-relative variance');ax[2].set(ylabel='Mean Q variance',xlabel='Frozen checkpoint / stage start (thousands of transitions)');ax[2].legend(fontsize=8)
for a in ax:a.grid(alpha=.2)
fig.savefig(OUT/'selection_and_q_drift.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
for k,step in enumerate([100000,150000,600000,650000]):
 vals=[float(mrow('own_policy',step,b)['mean_variance']) for b in range(1,5)]
 ax[k//2].plot(range(1,5),vals,marker='o',label=f'{step//1000}k')
for a in ax:a.set(xlabel='Trajectory-angle quartile',ylabel='Mean raw Q variance',xticks=[1,2,3,4]);a.legend();a.grid(alpha=.2)
fig.savefig(OUT/'variance_by_angle.png',dpi=180);plt.close(fig)

lines=['# Why variance selection shifts with trajectory angle','', '## Main finding', '', 'The sharp shifts track changes in the frozen ensemble’s raw Q-value levels, which have different angle dependence. The score is dominated by differences between members in their average Q level across actions. It therefore changes even when relative action preferences change much less. This is a property of the score; the available evidence does not establish why a particular DQN’s Q estimates moved.', '', 'At each observation, write a member’s Q-values as its action mean plus its action-centered values. Population variance across members, averaged over actions, equals **variance of member action means + mean variance of centered action values**. Both components here are computed directly from the same raw Q-values, without modifying training. Action means can vary with the observation; this is not necessarily one constant bias per network.', '', '## Evidence from actual training selections', '', 'All 89,638 existing variance selection records were read, with candidates grouped using the original pool’s angle quartiles. The table shows actual decisions, not the new matched probes. Stage labels use the frozen checkpoint at the stage start.', '']
rows=[]
for st in [2,3,12,13,14]:
 low=lrow(st,1); top=lrow(st,4);member=[]
 for m in range(3):
  z=next(z for z in logs if int(z['stage'])==st and int(z['member'])==m and int(z['band'])==4);member.append(f"{100*int(z['selected_n'])/int(z['total_decisions']):.1f}%")
 rows.append([f'{st*50}–{(st+1)*50}k',f"{100*top['selected']/top['decisions']:.1f}%",', '.join(member),f"{low['mean']:.3f}",f"{top['mean']:.3f}"])
lines += [table(['Stage','High-angle selected','Members 0, 1, 2','Mean candidate score Q1','Mean candidate score Q4'],rows),'', 'The three members’ selection streams have similar shares within each stage. The same frozen ensemble scores candidates for all three streams, so these are not independent trained-ensemble replications. Candidate scores shift from favoring lower angles at 100k and 600k to favoring high angles at 150k and 650k.', '', '## Matched scenarios and fixed observations', '', 'For a controlled descriptive check, 200 new deterministic batches of eight candidates from the saved training pool were probed using the existing checkpoints at 100k, 150k, 600k, 650k and 700k. Each used the existing mean-Q greedy policy for up to 16 steps plus the final observation; all five checkpoints saw identical candidate specifications. Scores from the saved 100k probe observations were then recomputed for every checkpoint, holding the observations fixed. These are hypothetical offline selections, not historical training choices. The fixed reference contains 27,200 observations. Fifteen original logged batches across the five stages and three members were independently replayed and reproduced exactly.', '']
rows=[]
for i,st in enumerate(steps):
 actual=lrow(st//50000,4);fr=frow(st)
 rows.append([f'{st//1000}k',f"{100*actual['selected']/actual['decisions']:.1f}%",f'{100*rate("own",i):.1f}%',f'{100*rate("fixed",i):.1f}%',f"{100*float(fr['offset_variance'])/float(fr['mean_variance']):.1f}%",f"{100*float(fr['offset_choice_agreement']):.1f}%"])
lines += [table(['Checkpoint / stage start','Actual high-angle','Matched probe: own policy','Matched probe: fixed observations','Offset share of mean variance','Original vs offset-only choice'],rows),'', 'Offset share is a ratio of sums across the fixed observation set; it is not the average of per-observation ratios. Offset-only choice uses the same fixed observations and candidates but ranks by the variance of member action means. The high-angle category is the saved training-pool upper quartile, at 2.3637467111 radians.', '']
for i,j in [(0,1),(2,3)]:
 ci=interval('fixed',i,j);lines.append(f'- On the same 200 batches and fixed observations, the high-angle selection change from {steps[i]//1000}k to {steps[j]//1000}k was {100*(rate("fixed",j)-rate("fixed",i)):+.1f} percentage points (paired batch bootstrap 95% interval {100*ci[0]:+.1f} to {100*ci[1]:+.1f}).')
lines += ['', 'The fixed-observation and own-policy results are close in these cases. They show that changing the network outputs on the same observations is sufficient to produce the reversal in this diagnostic. The observation path can still affect individual choices; the test does not isolate a unique causal effect of training or prove that policy changes never matter.', '', '## The 600k member-level divergence', '', 'On the identical 100k-reference observations, the action-averaged Q levels were:', '']
rows=[]
for step in [100000,150000,500000,550000,600000,650000,700000]:
 r=frow(step);rows.append([f'{step//1000}k',*[f"{float(r[f'mean_q_{i}']):.3f}" for i in range(3)],f"{float(r['mean_variance']):.3f}",f"{float(r['offset_variance']):.3f}",f"{float(r['relative_variance']):.3f}"])
lines += [table(['Checkpoint','Member 0 mean Q','Member 1 mean Q','Member 2 mean Q','Total variance','Q-level component','Action-relative component'],rows),'', 'At 600k, member 1 averages 2.31 while members 0 and 2 average 6.72 and 7.21 on the same observations. At 650k, member 1 rises to 5.99. The 600k score spike is overwhelmingly the member-level component (99.1% of mean variance). For low-angle observations that checkpoint’s mean Q values are approximately 5.74, 1.00 and 6.62; for high-angle observations they are 6.57, 3.00 and 6.86. Thus the low-angle gap around member 1 is larger and drives a low-angle preference. At 150k, the larger Q variance instead occurs in the high-angle quartile.', '', 'As a diagnostic only, removing each member’s action mean before computing variance would select high-angle candidates in 79.5% of the fixed 600k batches, versus 11.5% for raw variance. That alternative changes the uncertainty question and can create its own angle bias; it is not evidence that such a change would improve training.', '', '## Limits and next diagnostic', '', 'The checkpoints show when member 1’s Q level diverged, but the saved logs do not include per-update losses, historical replay-buffer contents or Bellman-target distributions. They cannot establish whether the divergence came from replay composition, target dynamics, optimization, or another cause. The sample and bootstrap characterize candidate-batch variation for these checkpoints, not uncertainty over independent training runs. Future work could log per-member Q means, centered action gaps and Bellman residuals on a fixed diagnostic set, alongside replay composition; these measurements alone would not demonstrate useful training experiences.', '', '## Artifacts', '', '- [Selection shifts and Q-level drift](selection_and_q_drift.png); [variance by angle quartile](variance_by_angle.png).', '- [Actual training-log summaries](training_log_bands.csv); [matched probe summaries](matched_probe_summary.csv); [all-checkpoint fixed-observation results](all_checkpoint_fixed_observations.csv).', '- [Probe data and Q traces](probe_data.npz); [all-checkpoint Q values](all_checkpoint_fixed_q.npz); [candidate specifications and checkpoint hashes](config.json); [replay audit](replay_audit.json).', '- Reproduce from `robotic_arm_ball_catching/`: `PYTHONPATH=. uv run python outputs/variance_shift_analysis/investigate.py`, then `PYTHONPATH=. uv run python outputs/variance_shift_analysis/all_checkpoints.py`, `PYTHONPATH=. uv run python outputs/variance_shift_analysis/audit_replay.py`, and `PYTHONPATH=. uv run python outputs/variance_shift_analysis/report.py`. These perform frozen inference and offline probes only.']
(OUT/'report.md').write_text('\n'.join(lines)+'\n')
