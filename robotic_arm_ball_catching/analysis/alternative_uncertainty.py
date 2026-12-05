"""Offline comparison of frozen ensemble scenario scores; never trains agents."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import softmax, xlogy
from scipy.stats import rankdata
from probly.quantification.measure.variance import variance_of_conditional_mean
from probly.representation.sample.numpy import NumpySample
from agents.uncertainty import ProblyUncertaintyEstimator
from scenario_selection.selection import ROOT, DQNEnsemble, RandomizedBallCatch, candidates, reset
from scenario_selection.trajectory_sampling import geometry

NAMES = ['entropy', 'variance', 'normalized_entropy', 'vote']
GROUPS = ['random_selection', 'uncertainty_selection', 'epsilon_selection', 'epsilon_decay_selection']
FACTORS = [0.1, 0.3, 1., 3., 10.]


def paths(group):
    root = ROOT / ('checkpoints' if group in GROUPS[:2] else f'outputs/{group}')
    return [root / group / f'member_{i}/step_750000.pt' for i in range(3)]


def entropy(q):
    p = softmax(q, axis=-1)
    mean = p.mean(axis=0)
    return -xlogy(mean, mean).sum(axis=-1) + xlogy(p, p).sum(axis=-1).mean(axis=0)


def scores(q):
    # q shape (members, observations, actions)
    centered = q - q.mean(axis=-1, keepdims=True)
    rms = np.sqrt(np.mean(centered ** 2, axis=(0, 2), keepdims=True))
    a = entropy(q)
    b = np.var(q, axis=0, ddof=0).mean(axis=-1)
    c = entropy(centered / np.maximum(rms, 1e-8))
    votes = np.argmax(q, axis=-1)
    counts = np.stack([(votes == i).sum(axis=0) for i in range(q.shape[-1])])
    d = 1 - counts.max(axis=0) / q.shape[0]
    return np.stack([a, b, c, d], axis=-1), int((rms < 1e-8).sum())


def verify(q):
    assert np.isfinite(q).all()
    result, _ = scores(q)
    assert np.isfinite(result).all()
    reference = ProblyUncertaintyEstimator().estimate(torch.tensor(q)).epistemic.numpy()
    np.testing.assert_allclose(result[:, 0], reference, atol=2e-6, rtol=2e-5)
    probly = variance_of_conditional_mean(NumpySample(array=q, sample_axis=0))
    np.testing.assert_allclose(probly.mean(axis=-1), result[:, 1], atol=1e-8, rtol=1e-6)
    for f in FACTORS:
        test, _ = scores(q * f)
        np.testing.assert_allclose(test[:, 1], result[:, 1] * f * f, atol=1e-7, rtol=1e-5)
        np.testing.assert_allclose(test[:, 2:], result[:, 2:], atol=2e-6, rtol=2e-5)


def run(n, out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    pool = np.load(ROOT / 'results/matched_scenario_selection/pool.npy')
    angles = np.array([geometry(x)[0] for x in pool])
    edges = np.quantile(angles, [.25, .5, .75])
    batches = [candidates(pool, (79001, 0, i)) for i in range(n)]
    config = dict(batches=n, batch_seed_key=[79001, 0], candidate_batch_size=8, probe_steps=16,
                  angle_edges=edges.tolist(), factors=FACTORS, groups=GROUPS,
                  checkpoint_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for g in GROUPS for p in paths(g)}, batches_manifest=batches)
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    env = RandomizedBallCatch()
    all_q, offsets, rows = [], [0], []
    timing = dict(probe=0., rollout=0., inference=0.)
    started = time.perf_counter()
    for gi, group in enumerate(GROUPS):
        model = DQNEnsemble.from_checkpoints(paths(group))
        for bi, batch in enumerate(batches):
            for ci, spec in enumerate(batch):
                start = time.perf_counter()
                obs = reset(env, spec)
                trace = []
                for _ in range(16):
                    tick = time.perf_counter(); q = model.q_values(obs).numpy(); timing['inference'] += time.perf_counter()-tick
                    trace.append(q)
                    obs, _, term, trunc, _ = env.step(int(q.mean(axis=0).argmax()))
                    if term or trunc: break
                trace.append(model.q_values(obs).numpy())
                timing['probe'] += time.perf_counter()-start
                qtrace = np.stack(trace, axis=1)
                all_q.append(qtrace.transpose(1, 0, 2)); offsets.append(offsets[-1] + len(trace))
                start = time.perf_counter()
                obs = reset(env, spec)
                steps = 0
                while True:
                    q = model.q_values(obs).numpy()
                    obs, _, term, trunc, info = env.step(int(q.mean(axis=0).argmax()))
                    steps += 1
                    if term or trunc: break
                timing['rollout'] += time.perf_counter()-start
                rows.append([gi, bi, ci, spec['index'], angles[spec['index']], int(info['caught']), steps, int(term), int(trunc)])
            if (bi + 1) % 25 == 0:
                print(f'{group}: {bi+1}/{n} batches', flush=True)
    env.close()
    q = np.concatenate(all_q)
    offsets = np.array(offsets)
    np.savez_compressed(out / 'raw.npz', q=q, offsets=offsets, rows=np.asarray(rows))
    verify(q[:min(500, len(q))].transpose(1, 0, 2))
    timing['simulation_total'] = time.perf_counter()-started
    (out / 'timing.json').write_text(json.dumps(timing, indent=2))
    report(out)


def report(out):
    data = np.load(out / 'raw.npz'); q = data['q']; offsets = data['offsets']; rows = data['rows']
    cfg = json.loads((out / 'config.json').read_text()); n = cfg['batches']; timing = json.loads((out / 'timing.json').read_text())
    all_scores = []; measure_times = []; floors = 0
    for f in FACTORS:
        tick = time.perf_counter(); values, floor = scores(q.transpose(1, 0, 2) * f); floors += floor
        aggregate = np.add.reduceat(values, offsets[:-1], axis=0) / np.diff(offsets)[:, None]
        # Sum integer vote-disagreement counts to avoid roundoff breaking exact ties.
        vote_counts = np.rint(values[:, 3] * 3).astype(np.int64)
        aggregate[:, 3] = np.add.reduceat(vote_counts, offsets[:-1]) / (3 * np.diff(offsets))
        all_scores.append(aggregate)
        measure_times.append(time.perf_counter()-tick)
    s = np.stack(all_scores).reshape(len(FACTORS), 4, n, 8, 4)
    np.savez_compressed(out / 'scores.npz', scores=s, factors=FACTORS)
    # Dedicated per-measure calculation timing includes the same NumPy input layout.
    x = q.transpose(1, 0, 2)
    ops = [lambda: entropy(x), lambda: np.var(x, axis=0, ddof=0).mean(axis=-1),
           lambda: entropy((x-x.mean(axis=-1, keepdims=True))/np.maximum(np.sqrt(np.mean((x-x.mean(axis=-1, keepdims=True))**2, axis=(0,2), keepdims=True)),1e-8)),
           lambda: 1-np.stack([(x.argmax(axis=-1)==a).sum(axis=0) for a in range(7)]).max(axis=0)/3]
    tms = []
    for op in ops:
        t = time.perf_counter(); op(); tms.append(time.perf_counter()-t)
    r = rows.reshape(4,n,8,-1); base = s[2]; ranking = np.full((4,4,4), np.nan); agreement = np.zeros((4,4,4))
    high = np.zeros((4,4)); diversity = np.zeros((4,4)); ties = np.zeros((4,4)); failure = np.zeros((4,4)); unique = np.zeros((4,4),int)
    strat = np.full((4,4,4),np.nan); score_fail = np.full((4,4),np.nan)
    scale_agreement = np.zeros((5,4,4)); scale_rank = np.full((5,4,4),np.nan)
    for g in range(4):
        for a in range(4):
            v=base[g,:,:,a]; selected=v.argmax(axis=1); rr=r[g,np.arange(n),selected]; counts=np.unique(rr[:,3],return_counts=True)[1]; p=counts/counts.sum()
            high[g,a]=(rr[:,4]>=cfg['angle_edges'][2]).mean(); diversity[g,a]=np.exp(-np.sum(p*np.log(p))); unique[g,a]=len(counts)
            ties[g,a]=(np.sum(v==v.max(axis=1,keepdims=True),axis=1)>1).mean(); failure[g,a]=1-rr[:,5].mean()
            for b in range(4):
                z=base[g,:,:,b]; agreement[g,a,b]=np.mean(selected==z.argmax(axis=1))
                correlations=[]
                for vx,vz in zip(v,z):
                    ra=rankdata(vx); rb=rankdata(vz)
                    if ra.std()>0 and rb.std()>0: correlations.append(np.corrcoef(ra,rb)[0,1])
                if correlations: ranking[g,a,b]=np.mean(correlations)
            for band in range(4):
                mask=np.searchsorted(cfg['angle_edges'],rr[:,4],side='right')==band
                if mask.any(): strat[g,a,band]=1-rr[mask,5].mean()
            success=r[g,:,:,5].ravel(); score_fail[g,a]=np.mean(v.ravel()[success==0])-np.mean(v.ravel()[success==1]) if 0<success.sum()<len(success) else np.nan
            for fi in range(5):
                z=s[fi,g,:,:,a]; scale_agreement[fi,g,a]=np.mean(selected==z.argmax(axis=1))
                cor=[]
                for vx,vz in zip(v,z):
                    ra=rankdata(vx); rb=rankdata(vz)
                    if ra.std()>0 and rb.std()>0: cor.append(np.corrcoef(ra,rb)[0,1])
                if cor: scale_rank[fi,g,a]=np.mean(cor)
    metrics=dict(ranking=ranking.tolist(), selection_agreement=agreement.tolist(), high_angle=high.tolist(), effective_diversity=diversity.tolist(), unique_ids=unique.tolist(), ties=ties.tolist(), failure=failure.tolist(), angle_stratified_failure=strat.tolist(), score_failure_minus_success=score_fail.tolist(), scale_selection_agreement=scale_agreement.tolist(), scale_rank_correlation=scale_rank.tolist(), measure_seconds=tms, normalization_floor_observations=floors)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=True))
    fig,ax=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    for j,(arr,title) in enumerate([(ranking,'Ranking agreement (Spearman)'),(agreement,'Selection agreement')]):
        im=ax[0,j].imshow(np.nanmean(arr,axis=0),vmin=-1 if j == 0 else 0,vmax=1,cmap='viridis'); ax[0,j].set_title(title); ax[0,j].set_xticks(range(4),NAMES,rotation=35,ha='right'); ax[0,j].set_yticks(range(4),NAMES); fig.colorbar(im,ax=ax[0,j])
    for j,(arr,title) in enumerate([(high,'High-angle selection rate'),(failure,'Selected scenario failure rate')]):
        for g in range(4): ax[1,j].plot(range(4),arr[g],marker='o',label=GROUPS[g])
        ax[1,j].set_xticks(range(4),NAMES,rotation=35,ha='right'); ax[1,j].set_title(title)
    ax[1,1].legend(fontsize=7); fig.savefig(out/'comparison.png',dpi=180); plt.close(fig)
    lines=['# Offline alternative uncertainty comparison','',f'{n} matched batches per ensemble; {n*8} scenarios per ensemble. All selections are hypothetical for frozen final ensembles. No training was performed.','', 'Probe uses mean-Q greedy actions for up to 16 steps plus the final observation; per-observation scores are averaged. Rollouts reset the same scenario and run to completion. The top training-pool angle quartile defines high angle. Lowest action and candidate indices break ties.','', 'Normalized entropy centers each member across actions and divides by shared centered RMS across members and actions at each observation (floor 1e-8). It removes common positive scale but may magnify tiny differences and removes magnitude. Variance uses population variance across members then averages actions. Votes use one minus modal vote fraction.','', 'Method A was checked against the existing probly estimator; Method B was checked against probly variance_of_conditional_mean(NumpySample, sample_axis=0), which uses ddof=0. Scaling and finite-value checks passed.','', f'Simulation time: {timing["simulation_total"]:.1f} s; probe {timing["probe"]:.1f} s; rollouts {timing["rollout"]:.1f} s. Scoring seconds on cached traces: {dict(zip(NAMES, [round(x,4) for x in tms]))}.', '', '## Per-ensemble results', '']
    for g,group in enumerate(GROUPS):
        lines += [f'### {group}', '', '| Measure | High angle | Effective IDs | Unique IDs | Tied maxima | Selected failure | Failure score difference |', '|---|---:|---:|---:|---:|---:|---:|']
        for a,name in enumerate(NAMES): lines.append(f'| {name} | {high[g,a]:.3f} | {diversity[g,a]:.1f} | {unique[g,a]} | {ties[g,a]:.3f} | {failure[g,a]:.3f} | {score_fail[g,a]:.4g} |')
        for title,arr in [('Ranking agreement',ranking[g]),('Selection agreement',agreement[g])]:
            lines += ['',title,'','| | '+' | '.join(NAMES)+' |','|---|'+'---:|'*4]
            for a,name in enumerate(NAMES): lines.append('| '+name+' | '+' | '.join(f'{v:.3f}' for v in arr[a])+' |')
        lines += ['', 'Failure rates by angle quartile (1 to 4), among hypothetical selected scenarios:','']
        for a,name in enumerate(NAMES): lines.append(f'- {name}: '+', '.join(f'{x:.3f}' for x in strat[g,a]))
    lines += ['', '## Q-scale sensitivity', '', 'Selection agreement with factor 1, by factor and ensemble (method order: '+', '.join(NAMES)+'). Rank correlations and raw scores are in metrics.json and scores.npz.', '']
    for fi,f in enumerate(FACTORS):
        for g,group in enumerate(GROUPS): lines.append(f'- {f:g} / {group}: '+', '.join(f'{x:.3f}' for x in scale_agreement[fi,g]))
    lines += ['', '## Interpretation and limitations', '', 'Score failure difference is the mean score on failed scenarios minus successful scenarios; it is descriptive and is on each measure’s own scale. Rank correlations exclude batches where either score is constant. Diversity depends on the number of selected batches and the finite candidate pool and must not be compared across unequal sample sizes. The ensemble is the unit of training history; there is one ensemble per strategy. Failures are not evidence of useful training experiences. Candidate and rollout data, Q traces, scores, checkpoint hashes, and exact settings are saved alongside this report.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')

if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--batches',type=int,required=True); parser.add_argument('--out',type=Path,required=True); args=parser.parse_args(); run(args.batches,args.out)
