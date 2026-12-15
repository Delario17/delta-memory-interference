"""Baseline memory writes with the project setting beta = 1."""

import torch
from torch import Tensor

from memory_updates import WriteRule, WriteStep


class AdditiveWriteRule(WriteRule[None]):
    """Accumulate the new value along the current key."""

    def initial_auxiliary(self, key_dim: int) -> None:
        return None

    def candidate_update(self, step: WriteStep, auxiliary: None) -> Tensor:
        return torch.outer(step.value, step.key)

    def update_auxiliary(self, step: WriteStep, auxiliary: None) -> None:
        return None


class DeltaRule(WriteRule[None]):
    """Write the difference between the desired value and the existing readout."""

    def initial_auxiliary(self, key_dim: int) -> None:
        return None

    def candidate_update(self, step: WriteStep, auxiliary: None) -> Tensor:
        return torch.outer(step.value - step.target_before, step.key)

    def update_auxiliary(self, step: WriteStep, auxiliary: None) -> None:
        return None


class DiagonalIADeltaRule(WriteRule[Tensor]):
    """Use the diagonal IA-DeltaNet recurrence from Section 3.4."""

    def initial_auxiliary(self, key_dim: int) -> Tensor:
        return torch.ones(key_dim, dtype=torch.float64, device="cpu")

    def candidate_update(self, step: WriteStep, auxiliary: Tensor) -> Tensor:
        preconditioned_key = step.key / auxiliary
        direction = preconditioned_key / (step.key @ preconditioned_key)
        return torch.outer(step.value - step.target_before, direction)

    def update_auxiliary(self, step: WriteStep, auxiliary: Tensor) -> Tensor:
        return auxiliary + step.key.square()
