"""Fixed-seed multi-key sequence generator and hand-calculable short sequence."""

from dataclasses import dataclass
from math import isfinite, sqrt

import torch
from torch import Tensor

from memory_updates import KeyId


DEFAULT_KEY_DIM = 32
DEFAULT_VALUE_DIM = 16
DEFAULT_NUM_GROUPS = 4
DEFAULT_KEYS_PER_GROUP = 6
DEFAULT_NUM_REWRITES = 128
DEFAULT_SAME_GROUP_PROB = 0.75

QUICK_RHOS = (0.0, 0.9, 0.99)
QUICK_BUDGETS = (2.0,)
QUICK_SEEDS = (0,)
QUICK_SEQUENCES_PER_SEED = 2

FULL_RHOS = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
FULL_BUDGETS = (1.0, 2.0, 4.0)
FULL_SEEDS = (0, 1, 2, 3, 4)
FULL_SEQUENCES_PER_SEED = 32


@dataclass(frozen=True)
class KeyEntry:
    key_id: KeyId
    group_id: int
    vector: Tensor


@dataclass(frozen=True)
class WriteEvent:
    step: int
    phase: str
    key_id: KeyId
    value: Tensor


@dataclass(frozen=True)
class WriteSequence:
    seq_id: int
    seed: int | None
    rho: float | None
    key_dim: int
    value_dim: int
    keys: dict[KeyId, KeyEntry]
    events: tuple[WriteEvent, ...]


def _cpu_tensor(values: list[float]) -> Tensor:
    return torch.tensor(values, dtype=torch.float64, device="cpu")


def _random_orthonormal_basis(
    key_dim: int, num_vectors: int, generator: torch.Generator
) -> Tensor:
    """Return a (key_dim, num_vectors) CPU float64 matrix with orthonormal columns."""
    raw = torch.randn((key_dim, key_dim), generator=generator, dtype=torch.float64, device="cpu")
    q, r = torch.linalg.qr(raw)
    diag = torch.diagonal(r)
    signs = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
    q = q * signs
    return q[:, :num_vectors].contiguous()


def _sample_unit_vectors(
    count: int, dim: int, generator: torch.Generator
) -> Tensor:
    """Sample `count` independent unit vectors of shape (count, dim) in CPU float64."""
    vectors = torch.empty((count, dim), dtype=torch.float64, device="cpu")
    for idx in range(count):
        while True:
            sample = torch.randn((dim,), generator=generator, dtype=torch.float64, device="cpu")
            norm = torch.linalg.vector_norm(sample).item()
            if norm > 1e-12:
                vectors[idx] = sample / norm
                break
    return vectors


def generate_key_bank(
    *,
    seed: int,
    rho: float,
    key_dim: int = DEFAULT_KEY_DIM,
    num_groups: int = DEFAULT_NUM_GROUPS,
    keys_per_group: int = DEFAULT_KEYS_PER_GROUP,
) -> dict[KeyId, KeyEntry]:
    """Construct grouped unit keys with exact within-group cosine `rho` and
    zero cross-group cosine, rotated by a seed-dependent orthogonal basis."""
    if not isfinite(rho) or rho < 0.0 or rho > 1.0:
        raise ValueError("rho must be finite and in [0, 1]")
    if num_groups < 1 or keys_per_group < 1:
        raise ValueError("num_groups and keys_per_group must be positive")
    needed_basis = num_groups * (1 + keys_per_group)
    if needed_basis > key_dim:
        raise ValueError(
            f"key_dim={key_dim} is too small for {num_groups} groups x {keys_per_group} keys "
            f"(requires at least {needed_basis})"
        )

    basis_gen = torch.Generator(device="cpu").manual_seed(seed)
    basis = _random_orthonormal_basis(key_dim, needed_basis, basis_gen)

    group_weight = sqrt(rho)
    unique_weight = sqrt(1.0 - rho)
    keys: dict[KeyId, KeyEntry] = {}
    unique_offset = num_groups

    for group_id in range(num_groups):
        group_dir = basis[:, group_id]
        for member_idx in range(keys_per_group):
            key_id = group_id * keys_per_group + member_idx
            unique_dir = basis[:, unique_offset + key_id]
            vector = group_weight * group_dir + unique_weight * unique_dir
            vector = vector / torch.linalg.vector_norm(vector)
            keys[key_id] = KeyEntry(key_id=key_id, group_id=group_id, vector=vector)

    return keys


def generate_sequences(
    *,
    seed: int,
    rho: float,
    num_sequences: int = FULL_SEQUENCES_PER_SEED,
    key_dim: int = DEFAULT_KEY_DIM,
    value_dim: int = DEFAULT_VALUE_DIM,
    num_groups: int = DEFAULT_NUM_GROUPS,
    keys_per_group: int = DEFAULT_KEYS_PER_GROUP,
    num_rewrites: int = DEFAULT_NUM_REWRITES,
    same_group_prob: float = DEFAULT_SAME_GROUP_PROB,
) -> tuple[WriteSequence, ...]:
    """Generate deterministic multi-key sequences shared across all methods.

    For a given `seed`, the 28-vector orthonormal basis is randomly rotated once,
    and each sequence writes all 24 keys in a shuffled `init` phase followed by
    `num_rewrites` steps in the `rewrite` phase.
    """
    if num_sequences < 1:
        raise ValueError("num_sequences must be positive")
    if value_dim < 1:
        raise ValueError("value_dim must be positive")
    if num_rewrites < 0:
        raise ValueError("num_rewrites must be nonnegative")
    if not isfinite(same_group_prob) or same_group_prob < 0.0 or same_group_prob > 1.0:
        raise ValueError("same_group_prob must be in [0, 1]")
    if num_rewrites > 0:
        if same_group_prob > 0.0 and keys_per_group < 2:
            raise ValueError("keys_per_group must be >= 2 when same_group_prob > 0")
        if same_group_prob < 1.0 and num_groups < 2:
            raise ValueError("num_groups must be >= 2 when same_group_prob < 1")

    keys = generate_key_bank(
        seed=seed,
        rho=rho,
        key_dim=key_dim,
        num_groups=num_groups,
        keys_per_group=keys_per_group,
    )
    num_keys = num_groups * keys_per_group
    group_members: dict[int, list[int]] = {
        g: [g * keys_per_group + j for j in range(keys_per_group)]
        for g in range(num_groups)
    }
    other_group_members: dict[int, list[int]] = {
        g: [
            other_g * keys_per_group + j
            for other_g in range(num_groups)
            if other_g != g
            for j in range(keys_per_group)
        ]
        for g in range(num_groups)
    }

    # Separate deterministic RNG stream for sequence order and values (wrapped to uint64).
    seq_seed = (seed * 1_000_003 + 17) & ((1 << 64) - 1)
    seq_gen = torch.Generator(device="cpu").manual_seed(seq_seed)
    sequences: list[WriteSequence] = []

    for seq_id in range(num_sequences):
        total_steps = num_keys + num_rewrites
        values = _sample_unit_vectors(total_steps, value_dim, seq_gen)
        init_order = torch.randperm(
            num_keys, generator=seq_gen, device="cpu"
        ).tolist()

        events: list[WriteEvent] = []
        for step, key_id in enumerate(init_order):
            events.append(
                WriteEvent(step=step, phase="init", key_id=key_id, value=values[step])
            )

        prev_key_id = init_order[-1]
        for rewrite_idx in range(num_rewrites):
            step = num_keys + rewrite_idx
            prev_group = keys[prev_key_id].group_id
            draw = torch.rand(
                (), generator=seq_gen, dtype=torch.float64, device="cpu"
            ).item()
            if draw < same_group_prob:
                candidates = [kid for kid in group_members[prev_group] if kid != prev_key_id]
            else:
                candidates = other_group_members[prev_group]
            choice_idx = int(
                torch.randint(
                    len(candidates), (1,), generator=seq_gen, device="cpu"
                ).item()
            )
            key_id = candidates[choice_idx]
            events.append(
                WriteEvent(step=step, phase="rewrite", key_id=key_id, value=values[step])
            )
            prev_key_id = key_id

        sequences.append(
            WriteSequence(
                seq_id=seq_id,
                seed=seed,
                rho=rho,
                key_dim=key_dim,
                value_dim=value_dim,
                keys=keys,
                events=tuple(events),
            )
        )

    return tuple(sequences)


def build_short_hand_sequence() -> WriteSequence:
    """Return the fixed 7-step hand-calculable repeated-key sequence (d_k=4, d_v=2).

    Geometry (3-4-5 triples for exact finite-decimal hand checks):
      - Group 0: k0=[1,0,0,0], k1=[0.6,0.8,0,0], k2=[0,0.6,0.8,0]
        cos(k0, k1)=0.6, cos(k0, k2)=0.0, cos(k1, k2)=0.48
      - Group 1: k3=[0,0,0,1], orthogonal to all Group 0 keys

    Events cover: first step, cross-group orthogonal writes, same-group different-key
    writes (both unclipped and norm-clipped under max_update_norm=2.0), repeated-key
    latest-value updates, consecutive same-ID rewrite, and third-key drift transfer.
    """
    keys: dict[KeyId, KeyEntry] = {
        0: KeyEntry(key_id=0, group_id=0, vector=_cpu_tensor([1.0, 0.0, 0.0, 0.0])),
        1: KeyEntry(key_id=1, group_id=0, vector=_cpu_tensor([0.6, 0.8, 0.0, 0.0])),
        2: KeyEntry(key_id=2, group_id=0, vector=_cpu_tensor([0.0, 0.6, 0.8, 0.0])),
        3: KeyEntry(key_id=3, group_id=1, vector=_cpu_tensor([0.0, 0.0, 0.0, 1.0])),
    }
    raw_steps = (
        ("init", 2, [0.0, 1.0]),
        ("init", 3, [0.0, 1.0]),
        ("init", 0, [1.0, 0.0]),
        ("init", 1, [0.6, 0.8]),
        ("rewrite", 0, [-1.0, 0.0]),
        ("rewrite", 0, [1.0, 0.0]),
        ("rewrite", 3, [0.0, -1.0]),
    )
    events = tuple(
        WriteEvent(step=idx, phase=phase, key_id=key_id, value=_cpu_tensor(value))
        for idx, (phase, key_id, value) in enumerate(raw_steps)
    )
    return WriteSequence(
        seq_id=0,
        seed=None,
        rho=0.6,
        key_dim=4,
        value_dim=2,
        keys=keys,
        events=events,
    )
