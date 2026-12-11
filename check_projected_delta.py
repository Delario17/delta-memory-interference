"""Check the three-key projection formulas and history boundaries through write()."""

from math import isclose, sqrt

import torch
from torch import Tensor

from memory_updates import MemoryState, initialize, read, write
from projected_delta import ProjectedDeltaRule


SIMILARITIES = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
BUDGETS = (None, 1.0, 2.0, 4.0)


def tensor(data: list[float] | list[list[float]]) -> Tensor:
    return torch.tensor(data, dtype=torch.float64, device="cpu")


def check_close(actual: Tensor, expected: Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-12)


def check_three_keys(rule: ProjectedDeltaRule) -> None:
    target_key = tensor([1.0, 0.0, 0.0])
    third_key = tensor([0.0, 1 / sqrt(2), 1 / sqrt(2)])
    matrix = tensor([[0.0, 0.5, -0.5], [0.0, -0.25, 0.75]])
    initial = MemoryState(matrix, None)
    residual = tensor([0.6, 0.8])
    target = read(initial, target_key) + residual
    delta = write(rule, initial, target_key, target, "A")
    check_close(read(delta.state_after, target_key), target)
    check_close(delta.applied_update @ third_key, torch.zeros_like(residual))

    print("rho  raw_norm  applied_norm  target_error  protected_drift  third_drift  (budget=2)")
    for rho in SIMILARITIES:
        sine = sqrt(1 - rho**2)
        protected_key = tensor([rho, sine, 0.0])
        check_close(delta.applied_update @ protected_key, rho * residual)

        # Record B with zero residual, preserving the same S and target A in every trial.
        before = write(rule, initial, protected_key, read(initial, protected_key), "B").state_after
        check_close(before.matrix, matrix)
        expected_norm = 1 / sine
        expected_third_drift = -rho * residual / (sqrt(2) * sine)
        for budget in BUDGETS:
            result = write(rule, before, target_key, target, "A", max_update_norm=budget)
            scale = 1.0 if budget is None else min(1.0, budget / expected_norm)
            expected_error = (1 - scale) * residual
            target_error = target - read(result.state_after, target_key)
            check_close(target_error, expected_error)
            protected_drift = read(result.state_after, protected_key) - read(before, protected_key)
            check_close(protected_drift, torch.zeros_like(residual))
            third_drift = read(result.state_after, third_key) - read(before, third_key)
            check_close(third_drift, scale * expected_third_drift)
            check_close(result.applied_update @ third_key, third_drift)
            assert isclose(result.candidate_norm, expected_norm, rel_tol=0.0, abs_tol=1e-12)
            assert isclose(result.applied_norm, scale * expected_norm, rel_tol=0.0, abs_tol=1e-12)
            assert result.was_scaled == (scale < 1)
            if budget == 2:
                print(
                    f"{rho:.2f}  {result.candidate_norm:8.4f}  {result.applied_norm:12.4f}  "
                    f"{torch.linalg.vector_norm(target_error).item():12.4f}  "
                    f"{torch.linalg.vector_norm(protected_drift).item():15.2e}  "
                    f"{torch.linalg.vector_norm(third_drift).item():11.4f}"
                )
        check_close(before.matrix, matrix)
        assert before.auxiliary is not None and before.auxiliary.key_id == "B"


def check_guide_example(rule: ProjectedDeltaRule) -> None:
    target_key = tensor([1.0, 0.0])
    protected_key = tensor([0.6, 0.8])
    initial = MemoryState(tensor([[1.0, 0.0]]), None)
    before = write(rule, initial, protected_key, read(initial, protected_key), "B").state_after
    result = write(rule, before, target_key, tensor([3.0]), "A", max_update_norm=2)
    check_close(result.applied_update, tensor([[1.6, -1.2]]))
    check_close(read(result.state_after, target_key), tensor([2.6]))
    check_close(read(result.state_after, protected_key), tensor([0.6]))
    assert result.was_scaled and isclose(result.scale, 0.8, abs_tol=1e-12)


def check_boundaries(rule: ProjectedDeltaRule) -> None:
    key = tensor([1.0, 0.0])
    initial = initialize(rule, key_dim=2, value_dim=1)
    first = write(rule, initial, key, tensor([1.0]), 1)
    check_close(read(first.state_after, key), tensor([1.0]))
    repeated = write(rule, first.state_after, key, tensor([2.0]), 1)
    check_close(read(repeated.state_after, key), tensor([2.0]))
    check_close(read(first.state_after, key), tensor([1.0]))

    for collinear in (key, -key):
        skipped = write(rule, repeated.state_after, collinear, tensor([3.0]), 2)
        check_close(skipped.state_after.matrix, repeated.state_after.matrix)
        assert skipped.candidate_norm == skipped.applied_norm == 0 and not skipped.was_scaled
        assert skipped.state_after.auxiliary is not None and skipped.state_after.auxiliary.key_id == 2
        resumed = write(rule, skipped.state_after, collinear, tensor([3.0]), 2)
        check_close(read(resumed.state_after, collinear), tensor([3.0]))

    protected = tensor([0.6, 0.8])
    perpendicular = tensor([-0.8, 0.6])
    before = write(rule, initial, protected, tensor([1.0]), "P").state_after
    for sine in (5e-7, 2e-6):
        near = sqrt(1 - sine**2) * protected + sine * perpendicular
        trial = write(rule, before, near, tensor([2.0]), "near", max_update_norm=2)
        if sine == 5e-7:
            assert trial.candidate_norm == trial.applied_norm == 0
        else:
            assert trial.was_scaled and isclose(trial.applied_norm, 2.0, abs_tol=1e-12)
        check_close(read(trial.state_after, protected), read(before, protected))

    next_key = tensor([0.0, 1.0])
    zero_budget = write(rule, first.state_after, next_key, tensor([2.0]), 3, max_update_norm=0)
    assert zero_budget.applied_norm == 0 and zero_budget.was_scaled
    assert zero_budget.state_after.auxiliary is not None
    assert zero_budget.state_after.auxiliary.key_id == 3
    check_close(zero_budget.state_after.auxiliary.key, next_key)
    check_close(zero_budget.state_after.matrix, first.state_after.matrix)


if __name__ == "__main__":
    rule = ProjectedDeltaRule()
    check_three_keys(rule)
    check_guide_example(rule)
    check_boundaries(rule)
    print("Projected Delta checks passed.")
