"""Delta Rule with an orthogonal write that preserves the previous key."""

from dataclasses import dataclass

import torch
from torch import Tensor

from memory_updates import KeyId, WriteRule, WriteStep


_MIN_PROJECTION_NORM_SQUARED = 1e-12


@dataclass(frozen=True)
class _PreviousWrite:
    key_id: KeyId
    key: Tensor


class ProjectedDeltaRule(WriteRule[_PreviousWrite | None]):
    """Use the previous write event as the one key to protect."""

    def initial_auxiliary(self, key_dim: int) -> None:
        return None

    def candidate_update(self, step: WriteStep, auxiliary: _PreviousWrite | None) -> Tensor:
        residual = step.value - step.target_before
        if auxiliary is None or auxiliary.key_id == step.key_id:
            return torch.outer(residual, step.key)

        protected_key = auxiliary.key
        protected_norm_squared = protected_key @ protected_key
        direction = step.key - (step.key @ protected_key / protected_norm_squared) * protected_key

        # Remove roundoff along the protected key before amplifying a small projection.
        direction = direction - (direction @ protected_key / protected_norm_squared) * protected_key
        norm_squared = direction @ direction
        if norm_squared.item() <= _MIN_PROJECTION_NORM_SQUARED:
            return residual.new_zeros((residual.numel(), step.key.numel()))

        # For unit keys this denominator is 1 - (step.key @ protected_key)**2.
        return torch.outer(residual, direction / norm_squared)

    def update_auxiliary(
        self, step: WriteStep, auxiliary: _PreviousWrite | None
    ) -> _PreviousWrite:
        return _PreviousWrite(step.key_id, step.key.clone())
