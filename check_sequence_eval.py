"""Verify hand-calculable repeated-key sequence, multi-key generator, and evaluator."""

from dataclasses import replace
from math import isclose, sqrt

import torch
from torch import Tensor

from baselines import AdditiveWriteRule
from evaluation import (
    ConfigKey,
    StepRecord,
    evaluate_sequence,
    evaluate_sequences,
    summarize_by_config,
    summarize_records,
)
from memory_updates import WriteRule, WriteStep, initialize, read, write
from projected_delta import ProjectedDeltaRule
from sequences import (
    DEFAULT_KEY_DIM,
    DEFAULT_KEYS_PER_GROUP,
    DEFAULT_NUM_GROUPS,
    DEFAULT_NUM_REWRITES,
    DEFAULT_VALUE_DIM,
    FULL_RHOS,
    QUICK_RHOS,
    WriteEvent,
    WriteSequence,
    build_short_hand_sequence,
    generate_key_bank,
    generate_sequences,
)


TOL = 1e-12


class _LocalDeltaRule(WriteRule[None]):
    """Minimal plain Delta Rule for cross-checking metrics until baselines merge."""

    def initial_auxiliary(self, key_dim: int) -> None:
        return None

    def candidate_update(self, step: WriteStep, auxiliary: None) -> Tensor:
        return torch.outer(step.value - step.target_before, step.key)

    def update_auxiliary(self, step: WriteStep, auxiliary: None) -> None:
        return None


def _assert_close(actual: float | None, expected: float, label: str) -> None:
    assert actual is not None, f"{label}: expected {expected}, got None"
    assert isclose(actual, expected, rel_tol=0.0, abs_tol=TOL), (
        f"{label}: expected {expected:.12f}, got {actual:.12f}"
    )


def _naive_evaluate_sequence(
    rule: WriteRule,
    sequence: WriteSequence,
    *,
    max_update_norm: float | None,
) -> list[tuple[float, float | None, float | None, float | None, float | None]]:
    """Reference per-key read(before)/read(after) evaluator to verify vectorization."""
    state = initialize(rule, key_dim=sequence.key_dim, value_dim=sequence.value_dim)
    latest: dict[int | str, Tensor] = {}
    prev_id: int | str | None = None
    outputs = []

    for event in sequence.events:
        seen_before = list(latest.keys())
        key = sequence.keys[event.key_id].vector
        res = write(
            rule, state, key, event.value, event.key_id, max_update_norm=max_update_norm
        )
        latest[event.key_id] = event.value

        target_err = torch.linalg.vector_norm(
            read(res.state_after, key) - latest[event.key_id]
        ).item()

        prot_id = prev_id if (prev_id is not None and prev_id != event.key_id) else None
        if prot_id is not None:
            pk = sequence.keys[prot_id].vector
            p_after = read(res.state_after, pk)
            p_drift: float | None = torch.linalg.vector_norm(
                p_after - read(res.state_before, pk)
            ).item()
            p_err: float | None = torch.linalg.vector_norm(
                p_after - latest[prot_id]
            ).item()
        else:
            p_drift = None
            p_err = None

        other_ids = [oid for oid in seen_before if oid != event.key_id and oid != prot_id]
        if other_ids:
            drifts = []
            errs = []
            for oid in other_ids:
                ok = sequence.keys[oid].vector
                o_after = read(res.state_after, ok)
                drifts.append(
                    torch.linalg.vector_norm(o_after - read(res.state_before, ok)).item()
                )
                errs.append(torch.linalg.vector_norm(o_after - latest[oid]).item())
            o_drift: float | None = sum(drifts) / len(drifts)
            o_err: float | None = sum(errs) / len(errs)
        else:
            o_drift = None
            o_err = None

        outputs.append((target_err, p_drift, o_drift, p_err, o_err))
        state = res.state_after
        prev_id = event.key_id

    return outputs


def _assert_matches_naive(
    records: list[StepRecord],
    naive: list[tuple[float, float | None, float | None, float | None, float | None]],
    label: str,
) -> None:
    assert len(records) == len(naive)
    for rec, (t_err, p_drf, o_drf, p_err, o_err) in zip(records, naive, strict=True):
        _assert_close(rec.target_error, t_err, f"{label} step={rec.step} target_error")
        for actual, expected, name in (
            (rec.protected_drift, p_drf, "protected_drift"),
            (rec.other_mean_drift, o_drf, "other_mean_drift"),
            (rec.protected_error, p_err, "protected_error"),
            (rec.other_mean_error, o_err, "other_mean_error"),
        ):
            if expected is None:
                assert actual is None, f"{label} step={rec.step} {name} expected None"
            else:
                _assert_close(actual, expected, f"{label} step={rec.step} {name}")


def check_hand_sequence() -> None:
    seq = build_short_hand_sequence()

    # Check unit length and exact 3-4-5 pairwise cosines.
    for entry in seq.keys.values():
        _assert_close(
            torch.linalg.vector_norm(entry.vector).item(), 1.0, f"||k{entry.key_id}||"
        )
    for event in seq.events:
        _assert_close(
            torch.linalg.vector_norm(event.value).item(), 1.0, f"||v_{event.step}||"
        )
    _assert_close((seq.keys[0].vector @ seq.keys[1].vector).item(), 0.6, "cos(k0,k1)")
    _assert_close((seq.keys[0].vector @ seq.keys[2].vector).item(), 0.0, "cos(k0,k2)")
    _assert_close((seq.keys[1].vector @ seq.keys[2].vector).item(), 0.48, "cos(k1,k2)")
    for kid in (0, 1, 2):
        _assert_close((seq.keys[kid].vector @ seq.keys[3].vector).item(), 0.0, f"cos(k{kid},k3)")

    proj_rule = ProjectedDeltaRule()
    delta_rule = _LocalDeltaRule()

    proj_t2 = evaluate_sequence(
        proj_rule, seq, method="single_key_proj", max_update_norm=2.0, record_init=True
    )
    delta_t2 = evaluate_sequence(
        delta_rule, seq, method="delta", max_update_norm=2.0, record_init=True
    )
    proj_t4 = evaluate_sequence(
        proj_rule, seq, method="single_key_proj", max_update_norm=4.0, record_init=True
    )

    # Cross-check vectorized evaluator against naive per-key read(before)/read(after).
    _assert_matches_naive(
        proj_t2, _naive_evaluate_sequence(proj_rule, seq, max_update_norm=2.0), "proj tau=2"
    )
    _assert_matches_naive(
        delta_t2, _naive_evaluate_sequence(delta_rule, seq, max_update_norm=2.0), "delta tau=2"
    )

    # Check grouping, protected-key, and history-partition flags on every step.
    expected_flags = [
        # (prev, prot, num_other, same_key, same_group_diff_key, cross_group)
        (None, None, 0, False, False, False),
        (2, 2, 0, False, False, True),
        (3, 3, 1, False, False, True),
        (0, 0, 2, False, True, False),
        (1, 1, 2, False, True, False),
        (0, None, 3, True, False, False),
        (0, 0, 2, False, False, True),
    ]
    for rec, (prev_id, prot_id, n_oth, sk, sg_dk, xg) in zip(
        proj_t2, expected_flags, strict=True
    ):
        assert rec.prev_key_id == prev_id
        assert rec.protected_key_id == prot_id
        assert rec.num_other_keys == n_oth
        assert rec.same_key_id == sk
        assert rec.same_group_diff_key == sg_dk
        assert rec.cross_group == xg

    # Exact hand-calculated checks at t=3 (unclipped interference transfer).
    _assert_close(delta_t2[3].candidate_norm, 0.32, "delta t=3 candidate_norm")
    _assert_close(delta_t2[3].target_error, 0.0, "delta t=3 target_error")
    _assert_close(delta_t2[3].protected_drift, 0.192, "delta t=3 protected_drift")
    _assert_close(delta_t2[3].other_mean_drift, 0.0768, "delta t=3 other_mean_drift")

    _assert_close(proj_t2[3].candidate_norm, 0.40, "proj t=3 candidate_norm")
    _assert_close(proj_t2[3].target_error, 0.0, "proj t=3 target_error")
    _assert_close(proj_t2[3].protected_drift, 0.0, "proj t=3 protected_drift")
    _assert_close(proj_t2[3].other_mean_drift, 0.12, "proj t=3 other_mean_drift")
    _assert_close(proj_t2[3].protected_error, 0.0, "proj t=3 protected_error")
    _assert_close(proj_t2[3].other_mean_error, 0.12, "proj t=3 other_mean_error")

    # Exact hand-calculated checks at t=4 under tau=2.0 (norm clipping & residual formula).
    # Single-key proj: raw=2.5 -> clipped to 2.0 (scale=0.8); residual=max(0, 2 - 2*0.8)=0.4;
    # protected k1 drift=0, error=0; k2 drift=0.72, k2 error=sqrt(0.72^2 + 0.24^2), k3=0.
    assert proj_t2[4].was_scaled is True
    _assert_close(proj_t2[4].candidate_norm, 2.5, "proj t=4 tau=2 candidate_norm")
    _assert_close(proj_t2[4].applied_norm, 2.0, "proj t=4 tau=2 applied_norm")
    _assert_close(proj_t2[4].scale, 0.8, "proj t=4 tau=2 scale")
    _assert_close(proj_t2[4].target_error, 0.4, "proj t=4 tau=2 target_error")
    _assert_close(proj_t2[4].protected_drift, 0.0, "proj t=4 tau=2 protected_drift")
    _assert_close(proj_t2[4].protected_error, 0.0, "proj t=4 tau=2 protected_error")
    _assert_close(proj_t2[4].other_mean_drift, 0.36, "proj t=4 tau=2 other_mean_drift")
    _assert_close(
        proj_t2[4].other_mean_error,
        0.5 * sqrt(0.72**2 + 0.24**2),
        "proj t=4 tau=2 other_mean_error",
    )

    # Under tau=4.0 (unclipped), t=4 has 0 target error and k2 drift=0.90 (mean=0.45).
    assert proj_t4[4].was_scaled is False
    _assert_close(proj_t4[4].target_error, 0.0, "proj t=4 tau=4 target_error")
    _assert_close(proj_t4[4].protected_drift, 0.0, "proj t=4 tau=4 protected_drift")
    _assert_close(proj_t4[4].other_mean_drift, 0.45, "proj t=4 tau=4 other_mean_drift")

    # t=5: consecutive same-ID rewrite falls back to Delta Rule; protected metrics are None.
    assert proj_t2[5].protected_drift is None and proj_t2[5].protected_error is None
    _assert_close(proj_t2[5].candidate_norm, 1.6, "proj t=5 tau=2 candidate_norm")
    _assert_close(proj_t2[5].target_error, 0.0, "proj t=5 tau=2 target_error")
    _assert_close(proj_t2[5].other_mean_drift, 0.32, "proj t=5 tau=2 other_mean_drift")

    # t=6: cross-group repeated-key rewrite of k3 has zero drift on all other keys.
    _assert_close(proj_t2[6].target_error, 0.0, "proj t=6 tau=2 target_error")
    _assert_close(proj_t2[6].protected_drift, 0.0, "proj t=6 tau=2 protected_drift")
    _assert_close(proj_t2[6].other_mean_drift, 0.0, "proj t=6 tau=2 other_mean_drift")

    print("Hand sequence (tau=2.0, single_key_proj):")
    print("step phase   kid prot sg_dk xgrp  cand_norm app_norm scl  tgt_err prot_drf oth_drf  prot_err oth_err")
    for r in proj_t2:
        prot_s = "-" if r.protected_key_id is None else str(r.protected_key_id)
        f = lambda x: "   -   " if x is None else f"{x:7.4f}"
        print(
            f"{r.step:4d} {r.phase:7s} {r.key_id:3d} {prot_s:>4s} "
            f"{str(r.same_group_diff_key):>5s} {str(r.cross_group):>4s} "
            f"{r.candidate_norm:9.4f} {r.applied_norm:8.4f} {str(r.was_scaled):>5s} "
            f"{r.target_error:7.4f} {f(r.protected_drift)} {f(r.other_mean_drift)} "
            f"{f(r.protected_error)} {f(r.other_mean_error)}"
        )


def check_multi_key_generator() -> None:
    expected_num_keys = DEFAULT_NUM_GROUPS * DEFAULT_KEYS_PER_GROUP

    # 1. Verify exact within-group cosine=rho and cross-group cosine=0 across all 7 rhos.
    for rho in FULL_RHOS:
        keys = generate_key_bank(seed=0, rho=rho)
        assert len(keys) == expected_num_keys
        for i in range(expected_num_keys):
            vi = keys[i].vector
            assert vi.shape == (DEFAULT_KEY_DIM,)
            assert vi.dtype == torch.float64 and vi.device.type == "cpu"
            _assert_close(torch.linalg.vector_norm(vi).item(), 1.0, f"rho={rho} ||k{i}||")
            for j in range(i + 1, expected_num_keys):
                vj = keys[j].vector
                expected_cos = rho if keys[i].group_id == keys[j].group_id else 0.0
                _assert_close((vi @ vj).item(), expected_cos, f"rho={rho} cos({i},{j})")

    # 2. Verify different seeds rotate the basis differently (not fixed to coordinate axes).
    keys_s0 = generate_key_bank(seed=0, rho=0.5)
    keys_s1 = generate_key_bank(seed=1, rho=0.5)
    assert not torch.allclose(keys_s0[0].vector, keys_s1[0].vector)
    max_axis_entry = keys_s0[0].vector.abs().max().item()
    assert max_axis_entry < 0.99, f"key appears axis-aligned: max entry={max_axis_entry}"

    # 3. Verify determinism: repeated generation with same (seed, rho) is bitwise identical,
    #    independent of global default device, and safe at 64-bit seed boundaries.
    seqs_a = generate_sequences(seed=0, rho=0.9, num_sequences=2)
    with torch.device("meta"):
        seqs_b = generate_sequences(seed=0, rho=0.9, num_sequences=2)
    assert len(seqs_a) == len(seqs_b) == 2
    for sa, sb in zip(seqs_a, seqs_b, strict=True):
        for kid in sa.keys:
            assert sb.keys[kid].vector.device.type == "cpu"
            assert torch.equal(sa.keys[kid].vector, sb.keys[kid].vector)
        assert len(sa.events) == expected_num_keys + DEFAULT_NUM_REWRITES
        for ea, eb in zip(sa.events, sb.events, strict=True):
            assert (ea.step, ea.phase, ea.key_id) == (eb.step, eb.phase, eb.key_id)
            assert eb.value.device.type == "cpu"
            assert torch.equal(ea.value, eb.value)
    max_u64_seqs = generate_sequences(seed=(1 << 64) - 1, rho=0.5, num_sequences=1)
    assert len(max_u64_seqs) == 1 and len(max_u64_seqs[0].events) == expected_num_keys + DEFAULT_NUM_REWRITES

    # 4. Verify init covers all 24 keys once, rewrite never repeats prev key, and same-group rate ~0.75.
    seqs_32 = generate_sequences(seed=0, rho=0.75, num_sequences=32)
    same_group_count = 0
    total_rewrites = 0
    for seq in seqs_32:
        init_events = [e for e in seq.events if e.phase == "init"]
        rewrite_events = [e for e in seq.events if e.phase == "rewrite"]
        assert len(init_events) == expected_num_keys
        assert len(rewrite_events) == DEFAULT_NUM_REWRITES
        assert {e.key_id for e in init_events} == set(range(expected_num_keys))

        prev_id = init_events[-1].key_id
        for ev in rewrite_events:
            assert ev.value.shape == (DEFAULT_VALUE_DIM,)
            _assert_close(torch.linalg.vector_norm(ev.value).item(), 1.0, "||rewrite value||")
            assert ev.key_id != prev_id, "rewrite must not pick the immediately preceding key"
            if seq.keys[ev.key_id].group_id == seq.keys[prev_id].group_id:
                same_group_count += 1
            total_rewrites += 1
            prev_id = ev.key_id

    empirical_rate = same_group_count / total_rewrites
    assert 0.70 <= empirical_rate <= 0.80, f"unexpected same-group rate: {empirical_rate:.4f}"


def check_quick_multikey_eval() -> None:
    rule = ProjectedDeltaRule()
    combined_records: list[StepRecord] = []
    single_summaries: dict[ConfigKey, dict[str, dict[str, float | int | None]]] = {}

    print("\nQuick multi-key check (ProjectedDeltaRule, seed=0, 2 seqs, budget=2.0, same-group rewrites):")
    print("rho   count  tgt_err  prot_drf  oth_drf  prot_err  oth_err  app_norm  scaled_rate")
    for rho in QUICK_RHOS:
        seqs = generate_sequences(seed=0, rho=rho, num_sequences=2)
        records = evaluate_sequences(
            rule, seqs, method="single_key_proj", max_update_norm=2.0, record_init=False
        )
        assert len(records) == 2 * DEFAULT_NUM_REWRITES
        assert all(r.applied_norm <= 2.0 + TOL for r in records)
        assert all(r.phase == "rewrite" for r in records)
        assert all(r.num_other_keys == 22 for r in records)

        # Spot-check first sequence against naive per-key evaluator.
        full_recs = evaluate_sequence(
            rule, seqs[0], method="single_key_proj", max_update_norm=2.0, record_init=True
        )
        _assert_matches_naive(
            full_recs,
            _naive_evaluate_sequence(rule, seqs[0], max_update_norm=2.0),
            f"multikey rho={rho}",
        )

        cell_summary = summarize_records(records, phase="rewrite")
        single_summaries[ConfigKey("single_key_proj", rho, 2.0, 0)] = cell_summary
        combined_records.extend(records)

        summary = cell_summary["same_group_diff_key"]
        assert summary["count"] > 0
        _assert_close(summary["protected_drift"], 0.0, f"rho={rho} protected_drift")
        if rho == 0.0:
            _assert_close(summary["target_error"], 0.0, "rho=0 target_error")
            _assert_close(summary["other_mean_drift"], 0.0, "rho=0 other_mean_drift")
            _assert_close(summary["scaled_rate"], 0.0, "rho=0 scaled_rate")
        if rho == 0.99:
            assert summary["scaled_rate"] is not None and summary["scaled_rate"] > 0.5
            assert summary["target_error"] is not None and summary["target_error"] > 0.5
            assert summary["other_mean_drift"] is not None and summary["other_mean_drift"] > 0.0

        print(
            f"{rho:4.2f}  {summary['count']:5d}  {summary['target_error']:7.4f}  "
            f"{summary['protected_drift']:8.2e}  {summary['other_mean_drift']:7.4f}  "
            f"{summary['protected_error']:8.4f}  {summary['other_mean_error']:7.4f}  "
            f"{summary['applied_norm']:8.4f}  {summary['scaled_rate']:11.4f}"
        )

    # Verify summarize_records rejects mixed configs and summarize_by_config separates them.
    try:
        summarize_records(combined_records, phase="rewrite")
    except ValueError:
        pass
    else:
        raise AssertionError("summarize_records should reject mixed experiment configs")

    grouped = summarize_by_config(combined_records, phase="rewrite")
    assert grouped == single_summaries


def check_effective_scaling_rate() -> None:
    rule = AdditiveWriteRule()
    template = build_short_hand_sequence()
    # Key 0 is the first coordinate axis, so each value below sets the candidate norm.
    for budget, norms, raw_flags, effective_flags in (
        (1.0, (1.0, 1.0000000000000002, 1.000001),
         (False, True, True), (False, False, True)),
        (0.0, (0.0, 1e-15), (False, True), (False, True)),
        (None, (2.0,), (False,), (False,)),
    ):
        events = tuple(
            WriteEvent(
                step=index,
                phase="rewrite",
                key_id=0,
                value=torch.tensor([norm, 0.0], dtype=torch.float64, device="cpu"),
            )
            for index, norm in enumerate(norms)
        )
        sequence = replace(template, events=events)
        records = evaluate_sequence(rule, sequence, method="additive", max_update_norm=budget)
        assert tuple(record.was_scaled for record in records) == raw_flags
        for record, effective in zip(records, effective_flags, strict=True):
            rate = summarize_records([record])["all"]["scaled_rate"]
            _assert_close(rate, float(effective), f"effective scaling at cap={budget}, step={record.step}")
        summaries = summarize_records(records)
        _assert_close(
            summaries["all"]["scaled_rate"], sum(effective_flags) / len(norms), f"cap={budget} rate"
        )
        assert summaries["cross_group"]["scaled_rate"] is None

    (sequence,) = generate_sequences(seed=0, rho=0.9, num_sequences=1)
    records = evaluate_sequence(rule, sequence, method="additive", max_update_norm=1.0)
    summaries = summarize_records(records)
    assert summaries["all"]["count"] == DEFAULT_NUM_REWRITES
    for group, summary in summaries.items():
        _assert_close(summary["scaled_rate"], 0.0, f"unit additive {group} rate")
    print("Effective scaling checks passed (budget boundary, zero budget, no cap, unit additive).")


def main() -> None:
    check_hand_sequence()
    check_multi_key_generator()
    check_effective_scaling_rate()
    check_quick_multikey_eval()
    print("\nSequence and evaluation checks passed.")


if __name__ == "__main__":
    main()
