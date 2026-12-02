"""Deciders that turn a sample of action values into actions (prototype for probly.decider).

Prototype of a contribution to probly. In probly it would live in ``probly/decider/action/``
next to ``probly/decider/categorical_distribution/`` and register its backends lazily via
``delayed_register``. Here both backends are imported directly; torch only if installed.

Example:
    >>> import torch
    >>> from probly.representation.sample.torch import TorchSample
    >>> q = torch.tensor([[[1.0, 1.0, 1.0], [0.5, 1.5, 0.4]]])  # (batch=1, actions=2, K=3)
    >>> sample = TorchSample(q, sample_dim=-1)
    >>> action_from_mean(sample).tolist()  # means 1.0 and 0.8, greedy takes the higher
    [0]
    >>> action_from_ucb(sample, beta=1.0).tolist()  # the uncertain action gets a bonus
    [1]
    >>> action_from_lcb(sample, beta=1.0).tolist()  # the certain action is safer
    [0]
"""

import contextlib

from . import numpy as _numpy  # noqa: F401  (registers the NumPy implementations)
from ._common import (
    action_from_ids,
    action_from_lcb,
    action_from_mean,
    action_from_thompson,
    action_from_thompson_ucb,
    action_from_ucb,
)

with contextlib.suppress(ImportError):
    from . import torch as _torch  # noqa: F401  (registers the torch implementations)

__all__ = [
    "action_from_ids",
    "action_from_lcb",
    "action_from_mean",
    "action_from_thompson",
    "action_from_thompson_ucb",
    "action_from_ucb",
]
