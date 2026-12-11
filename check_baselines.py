"""Verify the three baseline rules through the shared read and write interface."""

from math import isclose, sqrt

import torch

from baselines import AdditiveWriteRule, DeltaRule, DiagonalIADeltaRule
from memory_updates import initialize, read, write


def tensor(values):
    return torch.tensor(values, dtype=torch.float64, device="cpu")


def check_close(actual, expected):
    torch.testing.assert_close(actual, tensor(expected), rtol=0.0, atol=1e-12)


def check_additive_and_delta() -> None:
    key = tensor([1.0, 0.0])
    value = tensor([2.0, -1.0])
    for rule, repeated_candidate, repeated_read in (
        (AdditiveWriteRule(), [[2, 0], [-1, 0]], [4, -2]),
        (DeltaRule(), [[0, 0], [0, 0]], [2, -1]),
    ):
        state = initialize(rule, key_dim=2, value_dim=2)
        first = write(rule, state, key, value, "A")
        repeat = write(rule, first.state_after, key, value, "A")
        check_close(first.applied_update, [[2, 0], [-1, 0]])
        check_close(repeat.applied_update, repeated_candidate)
        check_close(read(repeat.state_after, key), repeated_read)
        assert repeat.state_after.auxiliary is None

        limited = write(rule, state, key, value, "A", max_update_norm=1.0)
        assert limited.was_scaled and isclose(limited.candidate_norm, sqrt(5))
        assert isclose(limited.applied_norm, 1.0, abs_tol=1e-12)
        check_close(limited.applied_update, [[2 / sqrt(5), 0], [-1 / sqrt(5), 0]])


def check_diagonal_ia() -> None:
    rule = DiagonalIADeltaRule()
    initial = initialize(rule, key_dim=2, value_dim=1)
    key_a = tensor([1, 0])
    key_b = tensor([3 / 5, 4 / 5])
    first = write(rule, initial, key_a, tensor([1]), "A")
    check_close(first.applied_update, [[1, 0]])
    check_close(initial.auxiliary, [1, 1])
    check_close(first.state_after.auxiliary, [2, 1])

    # The B residual is 2. With old h = (2, 1), its direction is (15, 40) / 41.
    target = tensor([13 / 5])
    second = write(rule, first.state_after, key_b, target, "B")
    check_close(second.applied_update, [[30 / 41, 80 / 41]])
    check_close(read(second.state_after, key_b), [13 / 5])
    check_close(second.state_before.auxiliary, [2, 1])
    check_close(second.state_after.auxiliary, [59 / 25, 41 / 25])
    assert not second.was_scaled

    for budget in (1.0, 0.0):
        limited = write(rule, first.state_after, key_b, target, "B", max_update_norm=budget)
        assert limited.was_scaled
        assert isclose(limited.candidate_norm, second.candidate_norm, abs_tol=1e-12)
        assert isclose(limited.applied_norm, budget, abs_tol=1e-12)
        check_close(limited.applied_update, [[3 * budget / sqrt(73), 8 * budget / sqrt(73)]])
        check_close(limited.state_after.auxiliary, [59 / 25, 41 / 25])


if __name__ == "__main__":
    check_additive_and_delta()
    check_diagonal_ia()
    print("Baseline formula and shared budget checks passed.")
