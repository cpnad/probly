import sys,json,numpy as np,torch
from pathlib import Path

from scenario_selection.selection import OUT,paths,ProblyUncertaintyEstimator,digest
# Step-zero weights are not included; recorded initialization hashes are preserved.
s=np.load('results/analysis/matched_selections.npy')
for st in range(15):
 a=s[s[:,1]==st]; print('stage',st,'top angles',np.mean(a[:,7]==3),np.mean(a[:,17]==3),'meanscore',a[:,12].mean(),a[:,22].mean())
q=np.load('results/analysis/initial_q.npy');centered=q-q.mean(axis=-1,keepdims=True);scale=np.sqrt(np.mean(centered**2,axis=(0,2,3)));e=ProblyUncertaintyEstimator()
for g in range(2):
 for mult in [1,scale[0]/scale[1],1/scale[g]]:
  print('sensitivity',g,'multiplier',mult,'uncertainty',e.estimate(torch.tensor((q[:,g]*mult).transpose(1,0,2))).epistemic.mean().item())
