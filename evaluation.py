"""Independent latest-value tracking and step-level evaluation for memory rules."""

from dataclasses import asdict, dataclass
from typing import Iterable, TypeVar

import torch
from torch import Tensor

from memory_updates import KeyId, WriteRule, initialize, read, write
from sequences import WriteSequence


Auxiliary = TypeVar("Auxiliary")


@dataclass(frozen=True)
class StepRecord:
    """Raw per-step evaluation record for tracing and downstream aggregation."""

    method: str
    seed: int | None
    seq_id: int
    step: int
    phase: str
    rho: float | None
    max_update_norm: float | None
    key_id: KeyId
    group_id: int
    prev_key_id: KeyId | None
    protected_key_id: KeyId | None
    same_key_id: bool
    same_group: bool | None
    same_group_diff_key: bool
    cross_group: bool
    pair_cosine: float | None
    candidate_norm: float
    applied_norm: float
    scale: float
    was_scaled: bool
    target_error: float
    protected_drift: float | None
    other_mean_drift: float | None
    protected_error: float | None
    other_mean_error: float | None
    num_other_keys: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def evaluate_sequence(
    rule: WriteRule[Auxiliary],
    sequence: WriteSequence,
    *,
    method: str,
    max_update_norm: float | None = None,
    record_init: bool = True,
) -> list[StepRecord]:
    """Run one shared sequence through `rule` and compute all evaluation metrics.

    The evaluator tracks each key's latest written value independently of model state.
    For every step:
      - target_error: ||S_after k - v||_2
      - protected_drift / protected_error: single-step drift and latest-value error
        for the immediately preceding key when its ID differs from the current key
      - other_mean_drift / other_mean_error: mean over all previously written keys
        excluding the current key and the protected key
    """
    state = initialize(rule, key_dim=sequence.key_dim, value_dim=sequence.value_dim)

    # Pre-stack key vectors so reading all historical keys is a single matmul.
    key_ids = list(sequence.keys.keys())
    id_to_col = {kid: idx for idx, kid in enumerate(key_ids)}
    num_keys = len(key_ids)
    key_matrix = torch.stack([sequence.keys[kid].vector for kid in key_ids], dim=1)
    latest_matrix = torch.zeros(
        (sequence.value_dim, num_keys), dtype=torch.float64, device="cpu"
    )
    seen_mask = torch.zeros((num_keys,), dtype=torch.bool, device="cpu")

    records: list[StepRecord] = []
    prev_key_id: KeyId | None = None

    for event in sequence.events:
        key_entry = sequence.keys[event.key_id]
        key_col = id_to_col[event.key_id]
        key = key_entry.vector
        value = event.value

        result = write(
            rule,
            state,
            key,
            value,
            event.key_id,
            max_update_norm=max_update_norm,
        )

        # Update independent latest-value table immediately after the write event.
        seen_before = seen_mask.clone()
        latest_matrix[:, key_col] = value
        seen_mask[key_col] = True

        same_key_id = prev_key_id is not None and prev_key_id == event.key_id
        protected_key_id = (
            prev_key_id if (prev_key_id is not None and not same_key_id) else None
        )

        if prev_key_id is None:
            same_group: bool | None = None
            same_group_diff_key = False
            cross_group = False
            pair_cosine: float | None = None
        else:
            prev_entry = sequence.keys[prev_key_id]
            same_group = key_entry.group_id == prev_entry.group_id
            same_group_diff_key = same_group and not same_key_id
            cross_group = not same_group
            pair_cosine = (key @ prev_entry.vector).item()

        should_record = record_init or event.phase == "rewrite"
        if should_record:
            target_after = read(result.state_after, key)
            target_error = torch.linalg.vector_norm(target_after - value).item()

            if protected_key_id is not None:
                prot_col = id_to_col[protected_key_id]
                prot_key = sequence.keys[protected_key_id].vector
                prot_before = read(result.state_before, prot_key)
                prot_after = read(result.state_after, prot_key)
                protected_drift: float | None = torch.linalg.vector_norm(
                    prot_after - prot_before
                ).item()
                protected_error: float | None = torch.linalg.vector_norm(
                    prot_after - latest_matrix[:, prot_col]
                ).item()
            else:
                protected_drift = None
                protected_error = None

            other_mask = seen_before.clone()
            other_mask[key_col] = False
            if protected_key_id is not None:
                other_mask[id_to_col[protected_key_id]] = False
            num_other = int(other_mask.sum().item())

            if num_other > 0:
                other_keys = key_matrix[:, other_mask]
                other_latest = latest_matrix[:, other_mask]
                other_drifts = torch.linalg.vector_norm(
                    result.applied_update @ other_keys, dim=0
                )
                other_after = result.state_after.matrix @ other_keys
                other_errors = torch.linalg.vector_norm(
                    other_after - other_latest, dim=0
                )
                other_mean_drift: float | None = other_drifts.mean().item()
                other_mean_error: float | None = other_errors.mean().item()
            else:
                other_mean_drift = None
                other_mean_error = None

            records.append(
                StepRecord(
                    method=method,
                    seed=sequence.seed,
                    seq_id=sequence.seq_id,
                    step=event.step,
                    phase=event.phase,
                    rho=sequence.rho,
                    max_update_norm=max_update_norm,
                    key_id=event.key_id,
                    group_id=key_entry.group_id,
                    prev_key_id=prev_key_id,
                    protected_key_id=protected_key_id,
                    same_key_id=same_key_id,
                    same_group=same_group,
                    same_group_diff_key=same_group_diff_key,
                    cross_group=cross_group,
                    pair_cosine=pair_cosine,
                    candidate_norm=result.candidate_norm,
                    applied_norm=result.applied_norm,
                    scale=result.scale,
                    was_scaled=result.was_scaled,
                    target_error=target_error,
                    protected_drift=protected_drift,
                    other_mean_drift=other_mean_drift,
                    protected_error=protected_error,
                    other_mean_error=other_mean_error,
                    num_other_keys=num_other,
                )
            )

        state = result.state_after
        prev_key_id = event.key_id

    return records


def evaluate_sequences(
    rule: WriteRule[Auxiliary],
    sequences: Iterable[WriteSequence],
    *,
    method: str,
    max_update_norm: float | None = None,
    record_init: bool = False,
) -> list[StepRecord]:
    """Evaluate a batch of sequences with the same rule and norm cap."""
    all_records: list[StepRecord] = []
    for seq in sequences:
        all_records.extend(
            evaluate_sequence(
                rule,
                seq,
                method=method,
                max_update_norm=max_update_norm,
                record_init=record_init,
            )
        )
    return all_records


def _mean_non_null(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    if not present:
        return None
    return sum(present) / len(present)


def effectively_scaled(record: StepRecord) -> bool:
    """Count scaling beyond float64 roundoff at a positive budget boundary."""
    cap = record.max_update_norm
    if cap is None:
        return False
    if cap == 0:
        return record.candidate_norm > 0
    return record.candidate_norm > cap + 1e-12


def _summarize_subset(subset: list[StepRecord]) -> dict[str, float | int | None]:
    count = len(subset)
    if count == 0:
        return {
            "count": 0,
            "target_error": None,
            "protected_drift": None,
            "other_mean_drift": None,
            "protected_error": None,
            "other_mean_error": None,
            "applied_norm": None,
            "scaled_rate": None,
        }
    return {
        "count": count,
        "target_error": sum(r.target_error for r in subset) / count,
        "protected_drift": _mean_non_null([r.protected_drift for r in subset]),
        "other_mean_drift": _mean_non_null([r.other_mean_drift for r in subset]),
        "protected_error": _mean_non_null([r.protected_error for r in subset]),
        "other_mean_error": _mean_non_null([r.other_mean_error for r in subset]),
        "applied_norm": sum(r.applied_norm for r in subset) / count,
        "scaled_rate": sum(1 for r in subset if effectively_scaled(r)) / count,
    }


@dataclass(frozen=True)
class ConfigKey:
    """Identifies one (method, rho, max_update_norm, seed) experimental cell."""

    method: str
    rho: float | None
    max_update_norm: float | None
    seed: int | None


def _config_key(record: StepRecord) -> ConfigKey:
    return ConfigKey(
        method=record.method,
        rho=record.rho,
        max_update_norm=record.max_update_norm,
        seed=record.seed,
    )


def summarize_records(
    records: Iterable[StepRecord], *, phase: str = "rewrite"
) -> dict[str, dict[str, float | int | None]]:
    """Aggregate records for a single (method, rho, max_update_norm, seed) config.

    Raises ValueError if records from multiple experimental configurations are mixed;
    use `summarize_by_config` to aggregate multi-config sweeps without merging cells.
    """
    filtered = [r for r in records if r.phase == phase]
    configs = {_config_key(r) for r in filtered}
    if len(configs) > 1:
        raise ValueError(
            "summarize_records received records from multiple experimental configs "
            f"({len(configs)} distinct cells); use summarize_by_config() instead."
        )
    same_group_diff = [r for r in filtered if r.same_group_diff_key]
    cross_group = [r for r in filtered if r.cross_group]
    return {
        "same_group_diff_key": _summarize_subset(same_group_diff),
        "cross_group": _summarize_subset(cross_group),
        "all": _summarize_subset(filtered),
    }


def summarize_by_config(
    records: Iterable[StepRecord], *, phase: str = "rewrite"
) -> dict[ConfigKey, dict[str, dict[str, float | int | None]]]:
    """Group records by (method, rho, max_update_norm, seed) and summarize each cell."""
    grouped: dict[ConfigKey, list[StepRecord]] = {}
    for record in records:
        if record.phase != phase:
            continue
        grouped.setdefault(_config_key(record), []).append(record)
    return {
        key: summarize_records(cell_records, phase=phase)
        for key, cell_records in grouped.items()
    }
