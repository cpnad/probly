"""Probly population variance of ensemble Q-values."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from probly.quantification.measure.variance import variance_of_conditional_mean
from probly.representation.sample.numpy import NumpySample


@dataclass(frozen=True)
class VarianceResult:
    """Action-averaged population Q-value variance per observation."""

    epistemic: torch.Tensor


class ProblyQVarianceEstimator:
    """Calculate member population variance, averaged over actions."""

    def estimate(self, q_values: torch.Tensor | Any) -> VarianceResult:
        """Calculate a variance score for each observation.

        Args:
            q_values: Q-values with leading ensemble and trailing action axes.

        Returns:
            The action-averaged variance with all observation axes preserved.

        Raises:
            ValueError: If ensemble or action dimensions are absent or empty.
        """
        values = torch.as_tensor(q_values)
        if values.ndim < 2 or values.shape[0] == 0 or values.shape[-1] == 0:
            raise ValueError('Q-values require nonempty ensemble and action dimensions')
        if not values.is_floating_point():
            values = values.float()
        sample = NumpySample(array=values.detach().cpu().numpy(), sample_axis=0)
        action_variances = variance_of_conditional_mean(sample)
        variance = np.asarray(action_variances.mean(axis=-1))
        return VarianceResult(epistemic=torch.as_tensor(variance, dtype=values.dtype, device=values.device))
