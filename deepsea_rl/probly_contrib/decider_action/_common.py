"""Common deciders that turn a sample of action values into actions.

A representation here is a sample of value predictions, e.g. Q-values from an ensemble,
with the actions on the last non-sample axis. For a batch of states that is a sample of
shape (batch, actions) with K members along the sample axis. The deciders return the index
of the chosen action for every batch element, i.e. an integer array of shape (batch,).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from flextype import flexdispatch

if TYPE_CHECKING:
    import numpy as np

    from probly.representation.representation import Representation

type UncertaintyKind = Literal["epistemic", "total"]


@flexdispatch
def action_from_mean(representation: Representation) -> object:
    """Choose the action with the highest mean value (greedy).

    Args:
        representation: Sample of action values, actions on the last non-sample axis.

    Returns:
        Index of the chosen action for every batch element.
    """
    msg = f"action_from_mean decider not supported for {type(representation).__name__}."
    raise NotImplementedError(msg)


@flexdispatch
def action_from_ucb(
    representation: Representation,
    beta: float = 1.0,
    uncertainty: UncertaintyKind = "epistemic",
) -> object:
    """Choose the action with the highest upper confidence bound, mean + beta * sigma.

    This is optimism in the face of uncertainty: actions the model knows little about get
    a bonus, which drives exploration. sigma is the square root of the variance component
    from :class:`~probly.quantification.decomposition.variance.SecondOrderVarianceDecomposition`.
    For samples of point predictions the aleatoric part is zero, so "epistemic" and "total"
    coincide. For samples of predictive distributions, "epistemic" ignores noise in the
    outcome and only rewards missing knowledge.

    References:
        Auer, Cesa-Bianchi, Fischer (2002). Finite-time Analysis of the Multiarmed Bandit Problem.
        Chen, Sidor, Abbeel, Schulman (2017). UCB Exploration via Q-Ensembles.

    Args:
        representation: Sample of action values, actions on the last non-sample axis.
        beta: Weight of the uncertainty bonus. 0 gives the greedy action.
        uncertainty: Which variance component to use, "epistemic" or "total".

    Returns:
        Index of the chosen action for every batch element.
    """
    msg = f"action_from_ucb decider not supported for {type(representation).__name__}."
    raise NotImplementedError(msg)


@flexdispatch
def action_from_lcb(
    representation: Representation,
    beta: float = 1.0,
    uncertainty: UncertaintyKind = "epistemic",
) -> object:
    """Choose the action with the highest lower confidence bound, mean - beta * sigma.

    The cautious counterpart of :func:`action_from_ucb`: actions with uncertain value are
    penalized. Useful when acting safely matters more than learning, e.g. at deployment
    or in offline reinforcement learning.

    Args:
        representation: Sample of action values, actions on the last non-sample axis.
        beta: Weight of the uncertainty penalty. 0 gives the greedy action.
        uncertainty: Which variance component to use, "epistemic" or "total".

    Returns:
        Index of the chosen action for every batch element.
    """
    msg = f"action_from_lcb decider not supported for {type(representation).__name__}."
    raise NotImplementedError(msg)


@flexdispatch
def action_from_thompson(
    representation: Representation,
    member: int | None = None,
    rng: np.random.Generator | None = None,
) -> object:
    """Thompson sampling: pick one member of the sample and act greedily with respect to it.

    Every member is treated as a plausible hypothesis about the true values. Passing the same
    ``member`` for a whole episode gives the deep exploration of Bootstrapped DQN.

    References:
        Thompson (1933). On the Likelihood that One Unknown Probability Exceeds Another.
        Osband, Blundell, Pritzel, Van Roy (2016). Deep Exploration via Bootstrapped DQN.

    Args:
        representation: Sample of action values, actions on the last non-sample axis.
        member: Index of the member to follow. If None, one is drawn uniformly with ``rng``.
        rng: Random generator used when ``member`` is None.

    Returns:
        Index of the chosen action for every batch element.
    """
    msg = f"action_from_thompson decider not supported for {type(representation).__name__}."
    raise NotImplementedError(msg)


def check_unweighted(sample: object) -> None:
    """Reject weighted samples.

    probly's variance decomposition (0.9.1 and main as of 2026-12) computes the variance over the
    members without the sample weights, while ``sample_mean`` uses them. Mean and sigma would then
    not fit together, so weighted samples are refused until that is resolved upstream.
    """
    if getattr(sample, "weights", None) is not None:
        msg = (
            "Weighted samples are not supported yet: probly's variance decomposition ignores sample "
            "weights, so mean and sigma would be inconsistent."
        )
        raise NotImplementedError(msg)


def check_uncertainty(uncertainty: str) -> None:
    """Raise a ValueError for an unknown uncertainty kind."""
    if uncertainty not in ("epistemic", "total"):
        msg = f"uncertainty must be 'epistemic' or 'total', got {uncertainty!r}."
        raise ValueError(msg)


def check_member(member: int, sample_size: int) -> None:
    """Raise an IndexError if member is out of range."""
    if not -sample_size <= member < sample_size:
        msg = f"member {member} out of range for a sample of size {sample_size}."
        raise IndexError(msg)


def draw_member(sample_size: int, member: int | None, rng: np.random.Generator | None) -> int:
    """Return the given member, or draw one uniformly if member is None."""
    if member is None:
        import numpy as np  # noqa: PLC0415

        generator = rng if rng is not None else np.random.default_rng()
        member = int(generator.integers(sample_size))
    check_member(member, sample_size)
    return member
