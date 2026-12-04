"""Probly-backed uncertainty estimation for DQN ensemble Q-values."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from probly.quantification import quantify
from probly.representation.distribution.numpy_categorical import (
    NumpyCategoricalDistributionSample,
    NumpyProbabilityCategoricalDistribution,
)


@dataclass(frozen=True)
class UncertaintyResult:
    """Epistemic, aleatoric and total uncertainty values."""

    epistemic: torch.Tensor
    aleatoric: torch.Tensor
    total: torch.Tensor


class ProblyUncertaintyEstimator:
    """Estimate ensemble uncertainty from softmaxed action preferences.

    Softmaxed Q-values represent action preferences, not calibrated return
    probabilities. Aleatoric uncertainty here therefore does not directly
    measure environmental randomness.
    """

    def __init__(self, temperature: float = 1.0) -> None:
        """Create an estimator with a positive softmax temperature."""
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def action_preferences(self, q_values: torch.Tensor | Any) -> torch.Tensor:
        """Convert raw Q-values to numerically stable action preferences."""
        values = torch.as_tensor(q_values)
        if not values.is_floating_point():
            values = values.float()
        logits = values / self.temperature
        return torch.softmax(logits, dim=-1)

    def estimate(self, q_values: torch.Tensor | Any) -> UncertaintyResult:
        """Quantify uncertainty for Q-values shaped ``(K, A)`` or ``(K, B, A)``."""
        values = torch.as_tensor(q_values)
        if values.ndim < 2:
            raise ValueError("q_values must include ensemble and action dimensions")

        single_observation = values.ndim == 2
        batch_shape = values.shape[1:-1]
        flattened = values.reshape(values.shape[0], -1, values.shape[-1])
        preferences = self.action_preferences(flattened)
        probabilities = preferences.detach().cpu().numpy()

        epistemic: list[float] = []
        aleatoric: list[float] = []
        total: list[float] = []
        for batch_index in range(probabilities.shape[1]):
            sample = NumpyCategoricalDistributionSample(
                array=NumpyProbabilityCategoricalDistribution(
                    array=np.asarray(probabilities[:, batch_index, :])
                ),
                sample_axis=0,
            )
            decomposition = quantify(sample)
            epistemic.append(float(decomposition.epistemic))
            aleatoric.append(float(decomposition.aleatoric))
            total.append(float(decomposition.total))

        output_shape = () if single_observation else batch_shape
        output_dtype = preferences.dtype
        output_device = preferences.device
        return UncertaintyResult(
            epistemic=torch.tensor(epistemic, dtype=output_dtype, device=output_device).reshape(
                output_shape
            ),
            aleatoric=torch.tensor(aleatoric, dtype=output_dtype, device=output_device).reshape(
                output_shape
            ),
            total=torch.tensor(total, dtype=output_dtype, device=output_device).reshape(
                output_shape
            ),
        )
