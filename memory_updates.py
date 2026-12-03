"""Shared CPU float64 interface for the project's recursive memory rules."""

from dataclasses import dataclass
from math import isclose, isfinite
from typing import Generic, Protocol, TypeVar

import torch
from torch import Tensor


Auxiliary = TypeVar("Auxiliary")
KeyId = int | str


@dataclass(frozen=True)
class MemoryState(Generic[Auxiliary]):
    matrix: Tensor
    auxiliary: Auxiliary


@dataclass(frozen=True)
class WriteStep:
    key: Tensor
    value: Tensor
    key_id: KeyId
    target_before: Tensor


class WriteRule(Protocol[Auxiliary]):
    """Method-specific hooks. Treat input tensors and auxiliary state as read-only."""

    def initial_auxiliary(self, key_dim: int) -> Auxiliary: ...

    def candidate_update(self, step: WriteStep, auxiliary: Auxiliary) -> Tensor: ...

    def update_auxiliary(self, step: WriteStep, auxiliary: Auxiliary) -> Auxiliary: ...


@dataclass(frozen=True)
class WriteResult(Generic[Auxiliary]):
    state_before: MemoryState[Auxiliary]
    state_after: MemoryState[Auxiliary]
    applied_update: Tensor
    candidate_norm: float
    applied_norm: float
    scale: float

    @property
    def was_scaled(self) -> bool:
        return self.scale < 1.0


def initialize(
    rule: WriteRule[Auxiliary], *, key_dim: int, value_dim: int
) -> MemoryState[Auxiliary]:
    """Start a sequence with zero memory and the rule's initial auxiliary state."""
    if key_dim < 1 or value_dim < 1:
        raise ValueError("key_dim and value_dim must be positive")
    matrix = torch.zeros((value_dim, key_dim), dtype=torch.float64, device="cpu")
    return MemoryState(matrix, rule.initial_auxiliary(key_dim))


def _check_vector(vector: Tensor, size: int, name: str) -> None:
    if vector.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},)")
    if vector.dtype != torch.float64 or vector.device.type != "cpu":
        raise ValueError(f"{name} must be a CPU float64 tensor")
    if not torch.isfinite(vector).all().item():
        raise ValueError(f"{name} must contain only finite values")


def read(state: MemoryState[Auxiliary], query: Tensor) -> Tensor:
    """Read one query as S @ query."""
    _check_vector(query, state.matrix.shape[1], "query")
    return state.matrix @ query


def write(
    rule: WriteRule[Auxiliary],
    state: MemoryState[Auxiliary],
    key: Tensor,
    value: Tensor,
    key_id: KeyId,
    *,
    max_update_norm: float | None = None,
) -> WriteResult[Auxiliary]:
    """Read old memory, compute and scale the candidate, then advance the rule."""
    if max_update_norm is not None and (
        not isfinite(max_update_norm) or max_update_norm < 0.0
    ):
        raise ValueError("max_update_norm must be finite and nonnegative, or None")

    value_dim, key_dim = state.matrix.shape
    _check_vector(key, key_dim, "key")
    _check_vector(value, value_dim, "value")
    if not isclose(torch.linalg.vector_norm(key).item(), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("write key must have unit length")

    step = WriteStep(key, value, key_id, state.matrix @ key)
    candidate = rule.candidate_update(step, state.auxiliary)
    if (
        candidate.shape != state.matrix.shape
        or candidate.dtype != state.matrix.dtype
        or candidate.device != state.matrix.device
    ):
        raise ValueError("candidate update must match the memory matrix shape, dtype and device")

    candidate_norm = torch.linalg.matrix_norm(candidate, ord="fro").item()
    if not isfinite(candidate_norm):
        raise ValueError("candidate update must have a finite Frobenius norm")

    scale = 1.0
    if max_update_norm is not None and candidate_norm > max_update_norm:
        scale = max_update_norm / candidate_norm
    applied_update = candidate * scale
    matrix_after = state.matrix + applied_update
    auxiliary_after = rule.update_auxiliary(step, state.auxiliary)

    return WriteResult(
        state_before=state,
        state_after=MemoryState(matrix_after, auxiliary_after),
        applied_update=applied_update,
        candidate_norm=candidate_norm,
        applied_norm=torch.linalg.matrix_norm(applied_update, ord="fro").item(),
        scale=scale,
    )
