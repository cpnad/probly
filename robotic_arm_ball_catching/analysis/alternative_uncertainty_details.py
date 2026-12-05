"""Add paired uncertainty intervals and diagnostics to the offline comparison."""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

NAMES = ['entropy', 'variance', 'normalized_entropy', 'vote']
GROUPS = ['random_selection', 'uncertainty_selection', 'epsilon_selection', 'epsilon_decay_selection']


def main(out):
    cfg = json.loads((out/'config.json').read_text()); metrics = json.loads((out/'metrics.json').read_text())
    raw = np.load(out/'raw.npz'); q=raw['q']; offsets=raw['offsets']; n=cfg['batches']; rows=raw['rows'].reshape(4,n,8,-1)
    values=np.load(out/'scores.npz')['scores']; base=values[2]
    assert np.isfinite(q).all() and np.isfinite(values).all()
    rng=np.random.default_rng(20261205); boots=rng.integers(n,size=(2000,n))
    lines=['', '## Additional diagnostics', '', 'Intervals below are 95% batch bootstrap intervals (2,000 resamples, seed 20261205), conditional on the four frozen ensembles; they do not represent training-seed uncertainty. Failures include all episodes without a catch, including truncations.', '']
    (out/'environment.json').write_text(json.dumps(dict(python=sys.version, platform=platform.platform(), numpy=np.__version__, reported_at=time.strftime('%Y-%m-%dT%H:%M:%S%z')), indent=2))
    lines += [f"High-angle threshold: {cfg['angle_edges'][2]:.10f} radians, the 75th percentile of the saved 10,000-trajectory training pool. The shared-RMS floor was triggered {metrics['normalization_floor_observations']} times across all observations and tested scaling factors.", '']
    all_details={}; fig,ax=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for g,group in enumerate(GROUPS):
        candidate_high=np.mean(rows[g,:,:,4]>=cfg['angle_edges'][2]); candidate_failure=1-rows[g,:,:,5].mean()
        details={}; lines += [f'### {group}', '', f'Uniform candidate baseline: {candidate_high:.3f} high angle, {candidate_failure:.3f} failure rate.', '', '| Measure | High-angle rate (95% CI) | Selected failure (95% CI) | Failure vs success mean score | Top tie count / mean size | Near-tied maxima |', '|---|---:|---:|---:|---:|---:|']
        for a,name in enumerate(NAMES):
            v=base[g,:,:,a]; index=v.argmax(axis=1); selected=rows[g,np.arange(n),index]; high=(selected[:,4]>=cfg['angle_edges'][2]).astype(float); fail=1-selected[:,5]
            hci=np.quantile(high[boots].mean(axis=1),[.025,.975]); fci=np.quantile(fail[boots].mean(axis=1),[.025,.975])
            top=v.max(axis=1,keepdims=True); ties=(v==top).sum(axis=1); near=(np.abs(v-top)<=1e-8+1e-6*np.abs(top)).sum(axis=1)
            failure=1-rows[g,:,:,5]; failed=v[failure==1]; success=v[failure==0]
            failavg=float(failed.mean()) if failed.size else np.nan; successavg=float(success.mean()) if success.size else np.nan
            lines.append(f'| {name} | {high.mean():.3f} [{hci[0]:.3f}, {hci[1]:.3f}] | {fail.mean():.3f} [{fci[0]:.3f}, {fci[1]:.3f}] | {failavg:.5g} vs {successavg:.5g} | {(ties>1).sum()} / {ties.mean():.2f} | {(near>1).mean():.3f} |')
            bands=np.searchsorted(cfg['angle_edges'], selected[:,4],side='right'); strata=[]
            for k in range(4):
                mask=bands==k; strata.append(dict(n=int(mask.sum()), failures=int(fail[mask].sum()), rate=float(fail[mask].mean()) if mask.any() else None))
            aucs=[]
            flat_band=np.searchsorted(cfg['angle_edges'], rows[g,:,:,4], side='right')
            for k in range(4):
                mask=flat_band==k; y=failure[mask]; z=v[mask]; nf=int(y.sum()); ns=len(y)-nf
                aucs.append(float((rankdata(z)[y==1].sum()-nf*(nf+1)/2)/(nf*ns)) if nf and ns else None)
            details[name]=dict(failure_auc_by_angle=aucs, high_ci=hci.tolist(), failure_ci=fci.tolist(), tie_size_mean=float(ties.mean()), near_tie_rate=float((near>1).mean()), failure_score_mean=failavg, success_score_mean=successavg, selected_failure_by_angle=strata)
        lines += ['', 'Selected failure counts by angle quartile:']
        for name in NAMES:
            lines.append('- '+name+': '+', '.join(f"{x['failures']}/{x['n']}" for x in details[name]['selected_failure_by_angle']))
        lines += ['', 'Failure discrimination by score (ROC AUC) among all candidates, angle quartiles 1 to 4; 0.5 is chance:']
        for name in NAMES:
            lines.append('- '+name+': '+', '.join('NA' if x is None else f'{x:.3f}' for x in details[name]['failure_auc_by_angle']))
        all_details[group]=details
        ax[0,0].plot(range(4),metrics['effective_diversity'][g],marker='o',label=group)
        ax[0,1].plot(range(4),metrics['ties'][g],marker='o',label=group)
        for a in range(4): ax[1,0].plot(cfg['factors'],np.array(metrics['scale_selection_agreement'])[:,g,a],alpha=.6,marker='.',label=NAMES[a] if g==0 else None)
        ax[1,1].plot(range(4),metrics['failure'][g],marker='o',label=group)
    for i,title in enumerate(['Effective selected trajectory IDs','Fraction with tied maxima','Selection agreement after Q scaling','Selected-scenario failure rate']): ax.flat[i].set_title(title)
    for i in [0,1,3]: ax.flat[i].set_xticks(range(4),NAMES,rotation=35,ha='right')
    ax[1,0].set_xscale('log'); ax[1,0].set_xlabel('Q scale factor'); ax[0,0].legend(fontsize=7); ax[1,0].legend(fontsize=7); fig.savefig(out/'diagnostics.png',dpi=180); plt.close(fig)
    lines += ['', 'Near ties use |score - maximum| <= 1e-8 + 1e-6 |maximum|; exact maximum ties use exact floating-point equality. Selection always uses the lowest candidate position, which can affect discrete vote results. Selected failure strata are descriptive and have different sample sizes across methods.']
    lines += ['', '## Plots and data', '', '- [Comparison plots](comparison.png)', '- [Diversity, ties, scaling and failure plots](diagnostics.png)', '- [Configuration and checkpoint hashes](config.json)', '- [Cached Q traces and rollout records](raw.npz)', '- [Scenario scores](scores.npz)', '- [Summary metrics](metrics.json)', '- [Detailed diagnostics](additional_metrics.json)', '', '## Recommendation', '', 'Prioritize raw Q-value variance as the next training experiment, with random and original-entropy controls and independent training seeds. Its hypothetical selected failure rates remain similar to original entropy in these frozen ensembles, while its ranking is unchanged by a common positive Q rescaling; its within-angle failure discrimination is mixed, so this is not evidence that it will improve learning. It also retains substantial high-angle concentration in three of the four ensembles and is sensitive to member-specific additive Q offsets. Consider angle-balanced sampling or a predeclared mixture as a separate controlled factor, not as evidence of improved utility.', '', 'Normalized entropy and votes strongly reverse the angle preference: each selects high-angle trajectories in at most 0.6% of batches here, compared with 25.1% among candidates. They mostly select low-angle trajectories and their selected failure rates are much lower in three ensembles. They deserve further diagnosis, but removing one bias by creating the opposite extreme does not establish a good training curriculum. Vote ties occur in roughly one in ten batches, so candidate-order tie-breaking also matters.', '', 'At a Q multiplier of 10 the original entropy selects the same candidate in only 4.3%-17.5% of batches across ensembles, while variance and normalized entropy preserve selections in this sweep. One vote choice changes at factor 3 for the fixed-epsilon ensemble due to floating-point rounding; mathematical invariance is not exact numerical invariance. These outcomes compare final frozen ensembles, not historical selections or future learning gains.', '', '## Scoring cost', '', 'Vectorized scoring time per cached observation and per candidate probe (microseconds; excludes simulation, model inference, I/O, and the per-scenario reduction):']
    for name, seconds in zip(NAMES, metrics['measure_seconds']):
        lines.append(f'- {name}: {seconds*1e6/len(q):.3f} microseconds/observation; {seconds*1e6/(len(offsets)-1):.3f} microseconds/candidate.')
    lines += ['', '## Reproduction', '', f'From robotic_arm_ball_catching/: `uv run python -m analysis.alternative_uncertainty --batches {n} --out outputs/alternative_uncertainty_new` followed by `uv run python -m analysis.alternative_uncertainty_details outputs/alternative_uncertainty_new`. Use a new directory; the script refuses to overwrite an existing one. The configuration records checkpoint SHA-256 hashes and all candidate specifications. The 10-batch pilot extrapolated to about 10 minutes of simulation, below the 45-minute threshold. The candidate stream is determined by keys (79001, 0, batch_index).', '', 'The entropy scores use a vectorized equivalent of the probly decomposition, checked against the existing probly estimator; scoring timings measure that vectorized implementation, not the existing per-observation Python/probly loop. Timings are one measurement on this machine and exclude input loading and one-time startup.', '', f'Traces contain {len(q):,} observations, across {len(offsets)-1:,} candidate probes. Full simulation includes policy inference and environment resets. Additional inference and score computation for analysis are separate from training.', '', 'The shared candidate pool and physics are fixed across ensembles; observation trajectories can differ across ensembles because each follows its own mean-Q policy. Repeated pool IDs are treated as the same trajectory for effective-ID counts even when physics or seeds differ.']
    (out/'additional_metrics.json').write_text(json.dumps(all_details,indent=2,allow_nan=True))
    with (out/'report.md').open('a') as f: f.write('\n'.join(lines)+'\n')

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('out',type=Path); args=p.parse_args(); main(args.out)
