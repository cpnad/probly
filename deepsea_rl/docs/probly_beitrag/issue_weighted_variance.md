# Entwurf: Issue an probly (gewichtete Stichproben)

Vor dem Absenden auf dem aktuellen `main` nachprüfen. Stand 2026-12-01: Der Fehler besteht in
v0.9.1 und auf `main` (dort in `quantification/measure/variance/_common.py`, `_variance_over_members`).

---

**Title:** Variance decomposition ignores sample weights

**Description**

For weighted samples of point predictions, `SecondOrderVarianceDecomposition` computes the
variance over the members without the weights, while `Sample.sample_mean()` and
`Sample.sample_var()` use them. Mean and uncertainty of the same sample then disagree.

**Reproduce (v0.9.1)**

```python
import torch
from probly.representation.sample.torch import TorchSample
from probly.quantification.decomposition.variance import SecondOrderVarianceDecomposition

s = TorchSample(torch.tensor([[[0.0, 10.0]]]), sample_dim=-1, weights=torch.tensor([0.9, 0.1]))
print(s.sample_mean())                            # tensor([[1.]])   weighted
print(s.sample_var())                             # tensor([[9.]])   weighted
print(SecondOrderVarianceDecomposition(s).epistemic)  # tensor([[25.]]) unweighted
print(SecondOrderVarianceDecomposition(s).total)      # tensor([[25.]]) unweighted
```

The same happens for `ArraySample` (NumPy).

**Expected**

`epistemic` and `total` equal the weighted variance (9 here), consistent with `sample_var()`.

**Where**

- v0.9.1: `quantification/measure/variance/torch.py` and `array.py` use `torch.var` / `np.var`
  over the sample axis.
- main: `_variance_over_members` in `quantification/measure/variance/_common.py` uses
  `members.mean(0)` without weights.

**Possible fix**

Use the sample's weights in `_variance_over_members` (or delegate to `sample.sample_var(ddof=0)`
for point samples), and add a test with a weighted sample for each backend. Happy to open a PR.

**Context**

Found while writing action-selection rules (UCB, Thompson) on top of probly samples for
uncertainty-driven exploration in reinforcement learning.
