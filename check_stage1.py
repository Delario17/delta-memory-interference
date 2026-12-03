"""Verify the shared write interface against a hand-computed sequence."""

from math import isclose

import torch
from torch import Tensor

from memory_updates import KeyId, WriteStep, initialize, read, write


class ExampleRule:
    """Use a Delta candidate and retain completed IDs to exercise auxiliary hooks."""

    def initial_auxiliary(self, key_dim: int) -> tuple[KeyId, ...]:
        return ()

    def candidate_update(self, step: WriteStep, auxiliary: tuple[KeyId, ...]) -> Tensor:
        expected_history = {(): "A", ("A",): "B", ("A", "B"): "A"}
        assert step.key_id == expected_history[auxiliary]
        return torch.outer(step.value - step.target_before, step.key)

    def update_auxiliary(self, step: WriteStep, auxiliary: tuple[KeyId, ...]) -> tuple[KeyId, ...]:
        return (*auxiliary, step.key_id)


def tensor(data: list[float] | list[list[float]]) -> Tensor:
    return torch.tensor(data, dtype=torch.float64, device="cpu")


def check_close(actual: Tensor, expected: Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-12)


def main() -> None:
    rule = ExampleRule()
    state = initialize(rule, key_dim=2, value_dim=1)
    keys = {"A": tensor([1.0, 0.0]), "B": tensor([0.6, 0.8])}
    sequence = [("A", 1.0), ("B", -1.0), ("A", -1.0)]
    expected_matrices = [[0.0, 0.0], [1.0, 0.0], [0.4, -0.8], [-0.6, -0.8]]
    expected_candidate_norms = [1.0, 1.6, 1.4]
    expected_metrics = [(0.0, None, None), (0.6, 0.6, 0.6), (0.4, 0.6, 0.0)]
    latest_values: dict[str, Tensor] = {}
    cap = 1.0

    print("step key candidate_norm applied_norm scaled target_error other_drift other_error")
    for index, (key_id, scalar_value) in enumerate(sequence):
        key = keys[key_id]
        value = tensor([scalar_value])
        result = write(rule, state, key, value, key_id, max_update_norm=cap)
        before = result.state_before
        after = result.state_after
        expected_before = tensor([expected_matrices[index]])
        expected_after = tensor([expected_matrices[index + 1]])
        check_close(before.matrix, expected_before)
        check_close(after.matrix, expected_after)
        check_close(result.applied_update, expected_after - expected_before)
        assert isclose(result.candidate_norm, expected_candidate_norms[index], abs_tol=1e-12)
        assert isclose(result.applied_norm, cap, abs_tol=1e-12)
        assert result.was_scaled == (index > 0)
        assert before.auxiliary == tuple(item[0] for item in sequence[:index])
        assert after.auxiliary == (*before.auxiliary, key_id)

        latest_values[key_id] = value
        target_error = torch.linalg.vector_norm(read(after, key) - latest_values[key_id]).item()
        other_drift = other_error = None
        for other_id in latest_values.keys() - {key_id}:
            other_key = keys[other_id]
            other_after = read(after, other_key)
            drift = result.applied_update @ other_key
            check_close(drift, other_after - read(before, other_key))
            other_drift = torch.linalg.vector_norm(drift).item()
            other_error = torch.linalg.vector_norm(other_after - latest_values[other_id]).item()

        metrics = (target_error, other_drift, other_error)
        for actual, expected in zip(metrics, expected_metrics[index], strict=True):
            if expected is None:
                assert actual is None
            else:
                assert actual is not None and isclose(actual, expected, abs_tol=1e-12)
        metric_columns = " ".join("-" if metric is None else f"{metric:.2f}" for metric in metrics)
        print(
            f"{index + 1:4} {key_id:>3} {result.candidate_norm:14.2f} "
            f"{result.applied_norm:12.2f} {str(result.was_scaled):>6} {metric_columns}"
        )
        state = after

    initial = initialize(rule, key_dim=2, value_dim=1)
    without_cap = write(rule, initial, keys["A"], tensor([2.0]), "A")
    zero_cap = write(rule, initial, keys["A"], tensor([2.0]), "A", max_update_norm=0.0)
    zero_update = write(rule, initial, keys["A"], tensor([0.0]), "A", max_update_norm=0.0)
    assert without_cap.applied_norm == 2.0 and not without_cap.was_scaled
    assert zero_cap.applied_norm == 0.0 and zero_cap.was_scaled
    assert zero_update.applied_norm == 0.0 and not zero_update.was_scaled
    assert zero_cap.state_after.auxiliary == ("A",)
    check_close(initial.matrix, tensor([[0.0, 0.0]]))
    print("Stage 1 checks passed.")


if __name__ == "__main__":
    main()
