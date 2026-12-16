"""Independent verification script for Wang Jiale's review tasks.

Workflow:
1. Independently recompute cross-seed statistics, paired delta-vs-projection
   comparisons, geometric drift formulas, and additive budget=1 effective
   scaling rates directly from `results/full/by_seed.csv`.
2. Cross-check independent results against `results/full/summary.csv`, the
   verification code in `docs/线性注意力中的记忆更新与串扰抑制.md#结果复核`, and key
   reported figures in the docs/README.
3. Validate `results/review-quick/` raw records and perform paired same-event
   step inspections (delta vs projection) for one same-group rewrite and one
   cross-group rewrite at rho=0.99, budget=2.0, including full metric dumps,
   formula substitutions/residuals, and readout-error source decomposition.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import platform
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines import DeltaRule
from memory_updates import initialize, read, write
from projected_delta import ProjectedDeltaRule
import sequences as seq

TOL = 1e-12
METRICS = (
    "target_error",
    "protected_drift",
    "other_mean_drift",
    "protected_error",
    "other_mean_error",
    "applied_norm",
    "scaled_rate",
)
PAIRED_DOC_METRICS = (
    "target_error",
    "other_mean_drift",
    "protected_error",
    "other_mean_error",
    "applied_norm",
)

# Representative paired events in results/review-quick/raw/rho_0.99_seed_0.csv.gz:
# - (seed=0, seq_id=0, step=25): same-group rewrite (key 21 after prev key 19, group 3)
#   where projection's previous step left a nonzero residual, clearly separating drift vs error.
# - (seed=0, seq_id=0, step=36): first cross-group rewrite (key 3 in group 0 after prev key 23 in group 3).
SAMPLE_SAME_EVENT = (0, 25)
SAMPLE_CROSS_EVENT = (0, 36)


def fmt(value: float | None, digits: int = 12) -> str:
    if value is None:
        return "None"
    if value == 0.0:
        return "0.0"
    if abs(value) < 1e-4 or abs(value) >= 1e5:
        return f"{value:.{digits}e}"
    return f"{value:.{digits}f}"


def fmt_sci(value: float) -> str:
    return f"{value:.6e}"


def sample_mean_and_std(values: list[float]) -> tuple[float, float | None]:
    n = len(values)
    mean = math.fsum(values) / n
    if n <= 1:
        return mean, None
    var = math.fsum((x - mean) ** 2 for x in values) / (n - 1)
    return mean, math.sqrt(var)


def classify_diff(diff: float, tol: float = TOL) -> str:
    if diff < -tol:
        return "lower"
    if diff > tol:
        return "higher"
    return "tied"


def run_git(*args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def geometric_drift_expected(method: str, group: str, rho: float, applied_norm: float) -> float:
    if group == "same_group_diff_key":
        factor = 4.0 * rho / 22.0
        if method == "projection":
            factor *= math.sqrt(1.0 - rho * rho) / (1.0 + rho)
        return factor * applied_norm
    if group == "cross_group":
        return (5.0 * rho / 22.0) * applied_norm
    raise ValueError(f"Unsupported group for geometric drift formula: {group}")


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def section(title: str) -> None:
    print()
    print("=" * 88)
    print(title)
    print("=" * 88)


def verify_environment() -> None:
    section("0. ENVIRONMENT, COMMIT & ARTIFACT INVENTORY")
    commit_full = run_git("rev-parse", "HEAD")
    commit_short = run_git("rev-parse", "--short", "HEAD")
    commit_subject = run_git("log", "-1", "--pretty=%s")
    branch = run_git("rev-parse", "--abbrev-ref", "HEAD")
    status_lines = run_git("status", "--short").splitlines()
    tracked_dirty = [line for line in status_lines if not line.startswith("?? ")]

    full_cfg = json.loads((ROOT / "results/full/config.json").read_text(encoding="utf-8"))
    quick_cfg = json.loads((ROOT / "results/review-quick/config.json").read_text(encoding="utf-8"))

    print(f"Repository root      : {ROOT}")
    print(f"Git branch / commit  : {branch} @ {commit_full} ({commit_short})")
    print(f"Commit subject       : {commit_subject}")
    print(f"Tracked dirty files  : {len(tracked_dirty)}")
    if tracked_dirty:
        for line in tracked_dirty:
            print(f"  DIRTY: {line}")
    print(f"Runtime environment  : Python {platform.python_version()}, PyTorch {torch.__version__}")
    print(f"results/full env     : Python {full_cfg['python']}, PyTorch {full_cfg['torch']}")
    print(f"results/review-quick : Python {quick_cfg['python']}, PyTorch {quick_cfg['torch']}")

    try:
        import matplotlib  # type: ignore

        mpl_status = f"installed ({matplotlib.__version__}, from {Path(matplotlib.__file__).parent})"
    except ModuleNotFoundError:
        mpl_status = "NOT installed in current sys.path (ModuleNotFoundError: No module named 'matplotlib')"
    print(f"matplotlib status    : {mpl_status}")

    quick_dir = ROOT / "results/review-quick"
    expected_quick_files = [
        "config.json",
        "by_seed.csv",
        "summary.csv",
        "raw/rho_0.0_seed_0.csv.gz",
        "raw/rho_0.9_seed_0.csv.gz",
        "raw/rho_0.99_seed_0.csv.gz",
        "main.png",
    ]
    print("Quick output check:")
    for rel in expected_quick_files:
        p = quick_dir / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty quick output: {rel}"
        extra = ""
        if rel == "main.png":
            sig = p.read_bytes()[:8]
            assert sig == b"\x89PNG\r\n\x1a\n", f"Invalid PNG signature in {rel}"
            extra = ", valid PNG"
        print(f"  - results/review-quick/{rel}: PRESENT ({p.stat().st_size} bytes{extra})")


def independent_full_recomputation() -> tuple[
    list[dict[str, str]],
    dict[tuple[str, float, float, str], dict[str, object]],
    dict[str, tuple[int, int, int]],
]:
    section("1. INDEPENDENT RECOMPUTATION FROM results/full/by_seed.csv")
    by_seed_rows = load_csv(ROOT / "results/full/by_seed.csv")
    print(f"Total rows in results/full/by_seed.csv: {len(by_seed_rows)}")

    methods = sorted({r["method"] for r in by_seed_rows})
    rhos = sorted({float(r["rho"]) for r in by_seed_rows})
    budgets = sorted({float(r["budget"]) for r in by_seed_rows})
    seeds = sorted({int(r["seed"]) for r in by_seed_rows})
    groups = sorted({r["group"] for r in by_seed_rows})
    print(f"Methods ({len(methods)}): {methods}")
    print(f"Rhos    ({len(rhos)}): {rhos}")
    print(f"Budgets ({len(budgets)}): {budgets}")
    print(f"Seeds   ({len(seeds)}): {seeds}")
    print(f"Groups  ({len(groups)}): {groups}")

    expected_total = len(methods) * len(rhos) * len(budgets) * len(seeds) * len(groups)
    assert len(by_seed_rows) == expected_total == 1260, f"Unexpected row count: {len(by_seed_rows)}"

    # Check key uniqueness and group cells independently.
    cell_groups: dict[tuple[str, float, float, str], list[dict[str, str]]] = defaultdict(list)
    seen_seed_keys: set[tuple[str, float, float, int, str]] = set()
    for r in by_seed_rows:
        sk = (r["method"], float(r["rho"]), float(r["budget"]), int(r["seed"]), r["group"])
        assert sk not in seen_seed_keys, f"Duplicate by_seed key: {sk}"
        seen_seed_keys.add(sk)
        ck = (r["method"], float(r["rho"]), float(r["budget"]), r["group"])
        cell_groups[ck].append(r)

    recomputed: dict[tuple[str, float, float, str], dict[str, object]] = {}
    for ck, rows in cell_groups.items():
        assert len(rows) == 5, f"Expected 5 seeds for {ck}, got {len(rows)}"
        entry: dict[str, object] = {
            "seeds": len(rows),
            "count": sum(int(r["count"]) for r in rows),
        }
        for m in METRICS:
            vals = [float(r[m]) for r in rows]
            mean, std = sample_mean_and_std(vals)
            entry[m + "_mean"] = mean
            entry[m + "_std"] = std
        recomputed[ck] = entry

    print(f"Independently aggregated summary cells: {len(recomputed)} (expected 252)")
    assert len(recomputed) == 252

    # 1A. Paired comparison on same_group_diff_key, excluding rho == 0.
    print("\n--- 1A. Paired Delta vs Projection (same_group_diff_key, rho > 0) ---")
    seed_pairs: dict[tuple[float, float, int, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for r in by_seed_rows:
        method = r["method"]
        rho = float(r["rho"])
        group = r["group"]
        if method in ("delta", "projection") and group == "same_group_diff_key" and rho > 0.0:
            key = (rho, float(r["budget"]), int(r["seed"]), group)
            seed_pairs[key][method] = r

    configs = sorted({(k[0], k[1]) for k in seed_pairs})
    print(f"Paired positive-rho configs : {len(configs)} (expected 18)")
    print(f"Paired per-seed rows        : {len(seed_pairs)} (expected 90)")
    assert len(configs) == 18
    assert len(seed_pairs) == 90

    count_mismatches = 0
    for key, pair in seed_pairs.items():
        assert set(pair.keys()) == {"delta", "projection"}, f"Incomplete pair: {key}"
        if int(pair["delta"]["count"]) != int(pair["projection"]["count"]):
            count_mismatches += 1
    print(f"Per-seed event count mismatches between delta & projection: {count_mismatches}")
    assert count_mismatches == 0

    # Independent cross-seed mean comparison across the 18 configs.
    print("\n18-config comparison (projection - delta, using independently recomputed 5-seed means, tol=1e-12):")
    independent_counts: dict[str, tuple[int, int, int]] = {}
    for metric in (*PAIRED_DOC_METRICS, "protected_drift", "scaled_rate"):
        diffs: list[tuple[float, float, float]] = []
        for rho, budget in configs:
            p_val = float(recomputed[("projection", rho, budget, "same_group_diff_key")][metric + "_mean"])
            d_val = float(recomputed[("delta", rho, budget, "same_group_diff_key")][metric + "_mean"])
            diffs.append((p_val - d_val, rho, budget))
        lower = [x for x in diffs if x[0] < -TOL]
        tied = [x for x in diffs if abs(x[0]) <= TOL]
        higher = [x for x in diffs if x[0] > TOL]
        independent_counts[metric] = (len(lower), len(tied), len(higher))
        min_d = min(diffs, key=lambda x: x[0])
        max_d = max(diffs, key=lambda x: x[0])
        min_abs = min(diffs, key=lambda x: abs(x[0]))
        print(
            f"  {metric:18s}: lower={len(lower):2d}, tied={len(tied):2d}, higher={len(higher):2d} "
            f"| min_diff={fmt_sci(min_d[0])} (rho={min_d[1]}, B={min_d[2]:g}) "
            f"| max_diff={fmt_sci(max_d[0])} (rho={max_d[1]}, B={max_d[2]:g}) "
            f"| min_|diff|={fmt_sci(abs(min_abs[0]))} (rho={min_abs[1]}, B={min_abs[2]:g})"
        )
        if metric == "target_error":
            print("    -> Tied target_error configs (|diff| <= 1e-12):")
            for diff_val, rho, budget in sorted(tied, key=lambda x: (x[2], x[1])):
                p_val = float(recomputed[("projection", rho, budget, "same_group_diff_key")]["target_error_mean"])
                d_val = float(recomputed[("delta", rho, budget, "same_group_diff_key")]["target_error_mean"])
                print(
                    f"       rho={rho}, budget={budget:g}: delta={fmt_sci(d_val)}, "
                    f"projection={fmt_sci(p_val)}, diff={fmt_sci(diff_val)}"
                )
            smallest_pos = min(higher, key=lambda x: x[0])
            print(
                f"    -> Smallest positive target_error diff among remaining 16 configs: "
                f"{fmt_sci(smallest_pos[0])} at (rho={smallest_pos[1]}, budget={smallest_pos[2]:g})"
            )

    assert independent_counts["target_error"] == (0, 2, 16)
    assert independent_counts["other_mean_drift"] == (18, 0, 0)
    assert independent_counts["protected_error"] == (18, 0, 0)
    assert independent_counts["other_mean_error"] == (18, 0, 0)
    assert independent_counts["applied_norm"] == (0, 0, 18)

    # Verify exact identity of the two tied target_error configs.
    tied_target_keys = sorted(
        (rho, budget)
        for rho, budget in configs
        if abs(
            float(recomputed[("projection", rho, budget, "same_group_diff_key")]["target_error_mean"])
            - float(recomputed[("delta", rho, budget, "same_group_diff_key")]["target_error_mean"])
        )
        <= TOL
    )
    assert tied_target_keys == [(0.25, 4.0), (0.5, 4.0)], f"Unexpected tied configs: {tied_target_keys}"

    # 90 per-seed pairs check.
    print("\n90 per-seed pairs comparison (projection - delta, same_group_diff_key, rho > 0, tol=1e-12):")
    for metric in (*PAIRED_DOC_METRICS, "protected_drift"):
        pdiffs = [
            (float(pair["projection"][metric]) - float(pair["delta"][metric]), k)
            for k, pair in sorted(seed_pairs.items())
        ]
        n_low = sum(d < -TOL for d, _ in pdiffs)
        n_tie = sum(abs(d) <= TOL for d, _ in pdiffs)
        n_high = sum(d > TOL for d, _ in pdiffs)
        worst_low = max(pdiffs, key=lambda x: x[0])
        most_neg = min(pdiffs, key=lambda x: x[0])
        print(
            f"  {metric:18s}: lower={n_low:2d}, tied={n_tie:2d}, higher={n_high:2d} "
            f"| min={fmt_sci(most_neg[0])} (rho={most_neg[1][0]}, B={most_neg[1][1]:g}, s={most_neg[1][2]}) "
            f"| max={fmt_sci(worst_low[0])} (rho={worst_low[1][0]}, B={worst_low[1][1]:g}, s={worst_low[1][2]})"
        )
        if metric == "target_error":
            tied_seed_keys = sorted(k for d, k in pdiffs if abs(d) <= TOL)
            extra_tied = [k for k in tied_seed_keys if (k[0], k[1]) not in ((0.25, 4.0), (0.5, 4.0))]
            print(
                f"    -> Tied target_error per-seed pairs ({len(tied_seed_keys)}): "
                f"10 from (0.25,4)&(0.5,4) + {len(extra_tied)} extra: "
                f"{[(k[0], k[1], k[2]) for k in extra_tied]}"
            )
    assert all(
        float(pair["projection"]["other_mean_drift"]) < float(pair["delta"]["other_mean_drift"]) - TOL
        for pair in seed_pairs.values()
    )

    # Orthogonal control (rho == 0) check.
    print("\n--- 1B. Orthogonal Control (rho == 0) Paired Check (delta vs projection) ---")
    for group in ("same_group_diff_key", "cross_group"):
        ortho_pairs: dict[tuple[float, int], dict[str, dict[str, str]]] = defaultdict(dict)
        for r in by_seed_rows:
            if r["method"] in ("delta", "projection") and float(r["rho"]) == 0.0 and r["group"] == group:
                ortho_pairs[(float(r["budget"]), int(r["seed"]))][r["method"]] = r
        max_ortho_diff = 0.0
        max_ortho_info = ""
        for (budget, seed), pair in ortho_pairs.items():
            for m in METRICS:
                d = abs(float(pair["projection"][m]) - float(pair["delta"][m]))
                if d > max_ortho_diff:
                    max_ortho_diff = d
                    max_ortho_info = f"budget={budget:g}, seed={seed}, metric={m}"
        print(
            f"  group={group:20s}: pairs={len(ortho_pairs):2d} (expected 15), "
            f"max |proj - delta| across all 7 metrics = {fmt_sci(max_ortho_diff)} ({max_ortho_info})"
        )
        assert len(ortho_pairs) == 15
        assert max_ortho_diff < TOL

    # 1C. Geometric drift formula check on by_seed.csv and independently recomputed means.
    print("\n--- 1C. Independent Geometric Drift Formula Check ---")
    by_seed_checked = 0
    max_by_seed_err = 0.0
    max_by_seed_loc = ""
    by_group_max: dict[tuple[str, str], tuple[float, str]] = {}
    for r in by_seed_rows:
        method = r["method"]
        group = r["group"]
        if method not in ("delta", "projection") or group == "all":
            continue
        rho = float(r["rho"])
        applied = float(r["applied_norm"])
        observed = float(r["other_mean_drift"])
        expected = geometric_drift_expected(method, group, rho, applied)
        err = abs(observed - expected)
        by_seed_checked += 1
        loc = f"method={method}, rho={rho}, budget={float(r['budget']):g}, seed={r['seed']}, group={group}"
        if err > max_by_seed_err:
            max_by_seed_err = err
            max_by_seed_loc = loc
        prev_err, _ = by_group_max.get((method, group), (-1.0, ""))
        if err > prev_err:
            by_group_max[(method, group)] = (err, loc)

    print(f"by_seed.csv formula rows checked: {by_seed_checked} (expected 420)")
    print(f"by_seed.csv max |observed - expected|: {fmt_sci(max_by_seed_err)} at [{max_by_seed_loc}]")
    for (method, group), (err, loc) in sorted(by_group_max.items()):
        print(f"  - ({method:10s}, {group:20s}): max_err={fmt_sci(err)} at [{loc}]")
    assert by_seed_checked == 420
    assert max_by_seed_err < TOL

    recomp_checked = 0
    max_recomp_err = 0.0
    max_recomp_loc = ""
    for (method, rho, budget, group), stats in recomputed.items():
        if method not in ("delta", "projection") or group == "all":
            continue
        expected = geometric_drift_expected(method, group, rho, float(stats["applied_norm_mean"]))
        observed = float(stats["other_mean_drift_mean"])
        err = abs(observed - expected)
        recomp_checked += 1
        if err > max_recomp_err:
            max_recomp_err = err
            max_recomp_loc = f"method={method}, rho={rho}, budget={budget:g}, group={group}"
    print(f"Recomputed summary formula cells checked: {recomp_checked} (expected 84)")
    print(f"Recomputed summary max |observed - expected|: {fmt_sci(max_recomp_err)} at [{max_recomp_loc}]")
    assert recomp_checked == 84
    assert max_recomp_err < TOL

    # 1D. Additive budget=1 effective scaling rate check (independent from by_seed.csv).
    print("\n--- 1D. Independent Additive Budget=1 Effective Scaling Rate Check ---")
    add_b1_seed = [r for r in by_seed_rows if r["method"] == "additive" and float(r["budget"]) == 1.0]
    add_b1_seed_nonzero = [r for r in add_b1_seed if float(r["scaled_rate"]) != 0.0]
    add_b1_seed_max_sr = max(abs(float(r["scaled_rate"])) for r in add_b1_seed)
    add_b1_seed_max_norm_err = max(abs(float(r["applied_norm"]) - 1.0) for r in add_b1_seed)

    add_b1_recomp = [
        (ck, stats)
        for ck, stats in recomputed.items()
        if ck[0] == "additive" and ck[2] == 1.0
    ]
    add_b1_recomp_nonzero_mean = [ck for ck, s in add_b1_recomp if float(s["scaled_rate_mean"]) != 0.0]
    add_b1_recomp_nonzero_std = [ck for ck, s in add_b1_recomp if float(s["scaled_rate_std"]) != 0.0]
    print(f"by_seed.csv additive budget=1 rows    : {len(add_b1_seed)} (expected 105)")
    print(f"  nonzero scaled_rate rows            : {len(add_b1_seed_nonzero)} (max |scaled_rate| = {fmt_sci(add_b1_seed_max_sr)})")
    print(f"  max |applied_norm - 1.0|            : {fmt_sci(add_b1_seed_max_norm_err)}")
    print(f"Recomputed additive budget=1 cells    : {len(add_b1_recomp)} (expected 21)")
    print(f"  nonzero scaled_rate_mean / std      : {len(add_b1_recomp_nonzero_mean)} / {len(add_b1_recomp_nonzero_std)}")
    assert len(add_b1_seed) == 105
    assert len(add_b1_seed_nonzero) == 0
    assert len(add_b1_recomp) == 21
    assert len(add_b1_recomp_nonzero_mean) == 0
    assert len(add_b1_recomp_nonzero_std) == 0

    return by_seed_rows, recomputed, independent_counts


def cross_check_summary_and_doc_code(
    recomputed: dict[tuple[str, float, float, str], dict[str, object]],
    independent_counts: dict[str, tuple[int, int, int]],
) -> None:
    section("2. CROSS-CHECK AGAINST results/full/summary.csv AND RESEARCH DOC CODE")
    summary_rows = load_csv(ROOT / "results/full/summary.csv")
    print(f"Total rows in results/full/summary.csv: {len(summary_rows)} (expected 252)")
    assert len(summary_rows) == 252

    summary_map: dict[tuple[str, float, float, str], dict[str, str]] = {}
    for r in summary_rows:
        ck = (r["method"], float(r["rho"]), float(r["budget"]), r["group"])
        assert ck not in summary_map, f"Duplicate summary key: {ck}"
        summary_map[ck] = r
    assert set(summary_map.keys()) == set(recomputed.keys()), "Key set mismatch between recomputed and summary.csv"

    # Compare every column against independently recomputed summary.
    global_max_diff = 0.0
    global_max_loc = ""
    col_max: dict[str, tuple[float, str]] = {}
    int_mismatches = 0
    for ck, row in summary_map.items():
        ref = recomputed[ck]
        if int(row["seeds"]) != int(ref["seeds"]) or int(row["count"]) != int(ref["count"]):
            int_mismatches += 1
        for m in METRICS:
            for suffix in ("_mean", "_std"):
                col = m + suffix
                diff = abs(float(row[col]) - float(ref[col]))
                loc = f"method={ck[0]}, rho={ck[1]}, budget={ck[2]:g}, group={ck[3]}, col={col}"
                if diff > global_max_diff:
                    global_max_diff = diff
                    global_max_loc = loc
                prev, _ = col_max.get(col, (-1.0, ""))
                if diff > prev:
                    col_max[col] = (diff, loc)

    print(f"Integer column (seeds, count) mismatches: {int_mismatches}")
    print(f"Global max |recomputed - summary.csv| across all 252 x 14 float entries: {fmt_sci(global_max_diff)}")
    print(f"  located at: {global_max_loc}")
    for col in sorted(col_max):
        d, loc = col_max[col]
        print(f"  - {col:24s}: max_diff={fmt_sci(d)} ({loc})")
    assert int_mismatches == 0
    assert global_max_diff < TOL

    # Additive budget=1 check directly on summary.csv.
    add_b1_sum = [r for r in summary_rows if r["method"] == "additive" and float(r["budget"]) == 1.0]
    add_b1_sum_nz_mean = sum(float(r["scaled_rate_mean"]) != 0.0 for r in add_b1_sum)
    add_b1_sum_nz_std = sum(float(r["scaled_rate_std"]) != 0.0 for r in add_b1_sum)
    add_b1_sum_max_mean = max(abs(float(r["scaled_rate_mean"])) for r in add_b1_sum)
    add_b1_sum_max_std = max(abs(float(r["scaled_rate_std"])) for r in add_b1_sum)
    print(
        f"\nsummary.csv additive budget=1 cells: {len(add_b1_sum)} (expected 21), "
        f"nonzero mean/std = {add_b1_sum_nz_mean}/{add_b1_sum_nz_std}, "
        f"max |mean| = {fmt_sci(add_b1_sum_max_mean)}, max |std| = {fmt_sci(add_b1_sum_max_std)}"
    )
    assert len(add_b1_sum) == 21 and add_b1_sum_nz_mean == 0 and add_b1_sum_nz_std == 0

    # Geometric formula check directly on summary.csv.
    sum_formula_checked = 0
    sum_formula_max = 0.0
    sum_formula_loc = ""
    for (method, rho, budget, group), row in summary_map.items():
        if method not in ("delta", "projection") or group == "all":
            continue
        expected = geometric_drift_expected(method, group, rho, float(row["applied_norm_mean"]))
        err = abs(float(row["other_mean_drift_mean"]) - expected)
        sum_formula_checked += 1
        if err > sum_formula_max:
            sum_formula_max = err
            sum_formula_loc = f"method={method}, rho={rho}, budget={budget:g}, group={group}"
    print(
        f"summary.csv geometric formula rows checked: {sum_formula_checked} (expected 84), "
        f"max |observed - expected| = {fmt_sci(sum_formula_max)} at [{sum_formula_loc}]"
    )
    assert sum_formula_checked == 84 and sum_formula_max < TOL

    # Check key numbers cited in docs/线性注意力中的记忆更新与串扰抑制.md and README.md.
    print("\nKey reported numbers check (docs & README vs summary.csv):")
    p_99_2_same = summary_map[("projection", 0.99, 2.0, "same_group_diff_key")]
    d_99_2_cross = summary_map[("delta", 0.99, 2.0, "cross_group")]
    p_99_2_cross = summary_map[("projection", 0.99, 2.0, "cross_group")]
    pred_99_2_same = (4.0 / 22.0) * (0.99 / 1.99) * math.sqrt(1.0 - 0.99**2) * 2.0
    obs_99_2_same = float(p_99_2_same["other_mean_drift_mean"])
    print(
        f"  - rho=0.99, B=2, projection same_group_diff_key: count={p_99_2_same['count']}, "
        f"scaled_rate_mean={p_99_2_same['scaled_rate_mean']}, applied_norm_mean={p_99_2_same['applied_norm_mean']}"
    )
    print(
        f"    formula(tau=2)={pred_99_2_same:.11f}, summary={obs_99_2_same:.11f}, "
        f"|diff|={fmt_sci(abs(obs_99_2_same - pred_99_2_same))}, doc_text=0.02551972338"
    )
    print(
        f"  - rho=0.99, B=2, cross_group other_mean_drift_mean: "
        f"delta={float(d_99_2_cross['other_mean_drift_mean']):.6f} (doc 0.3143), "
        f"projection={float(p_99_2_cross['other_mean_drift_mean']):.6f} (doc 0.2935)"
    )
    for b in (1.0, 2.0, 4.0):
        row = summary_map[("projection", 0.99, b, "same_group_diff_key")]
        print(
            f"  - rho=0.99, B={b:g}, projection same_group: "
            f"target_error={float(row['target_error_mean']):.4f} +/- {float(row['target_error_std']):.4f}, "
            f"other_mean_drift={float(row['other_mean_drift_mean']):.4f}, "
            f"other_mean_error={float(row['other_mean_error_mean']):.4f}"
        )
    print("  - README Table (rho=0.99, B=2, same_group_diff_key, 4 methods):")
    for m_name in ("additive", "delta", "diagonal_ia", "projection"):
        row = summary_map[(m_name, 0.99, 2.0, "same_group_diff_key")]
        print(
            f"      {m_name:11s}: target_err={float(row['target_error_mean']):.4f}, "
            f"prot_drift={float(row['protected_drift_mean']):.4f}, "
            f"other_drift={float(row['other_mean_drift_mean']):.4f}, "
            f"prot_err={float(row['protected_error_mean']):.4f}, "
            f"other_err={float(row['other_mean_error_mean']):.4f}, "
            f"applied={float(row['applied_norm_mean']):.4f}"
        )

    # Extract and execute the exact verification snippet from docs/线性注意力中的记忆更新与串扰抑制.md.
    print("\n--- 2B. Executing Exact Verification Code from docs/线性注意力中的记忆更新与串扰抑制.md ---")
    doc_path = ROOT / "docs/线性注意力中的记忆更新与串扰抑制.md"
    doc_text = doc_path.read_text(encoding="utf-8")
    match = re.search(r"python - <<'PY'\n(.*?)\nPY", doc_text, flags=re.DOTALL)
    assert match is not None, "Could not locate verification code snippet in research doc"
    snippet = match.group(1)
    proc = subprocess.run(
        [sys.executable, "-B", "-c", snippet],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    doc_lines = [line.strip() for line in proc.stdout.strip().splitlines() if line.strip()]
    print(f"Doc verification snippet exit code: {proc.returncode}")
    for line in doc_lines:
        print(f"  doc_output: {line}")
        parts = line.split()
        metric = parts[0]
        counts = (int(parts[1]), int(parts[2]), int(parts[3]))
        assert counts == independent_counts[metric], (
            f"Mismatch for {metric}: doc={counts} vs independent={independent_counts[metric]}"
        )
    print("Cross-check result: doc verification snippet matches independent recomputation 100%.")


def replay_and_inspect_event(
    *,
    sequences_batch: tuple[seq.WriteSequence, ...],
    raw_by_event: dict[tuple[str, int, int], dict[str, str]],
    seq_id: int,
    target_step: int,
    label: str,
) -> None:
    print()
    print("-" * 88)
    print(f"EVENT INSPECTION: {label} (rho=0.99, budget=2.0, seed=0, seq_id={seq_id}, step={target_step})")
    print("-" * 88)

    sequence = sequences_batch[seq_id]
    rho = float(sequence.rho)
    budget = 2.0
    key_ids = list(sequence.keys.keys())
    id_to_col = {kid: idx for idx, kid in enumerate(key_ids)}
    key_matrix = torch.stack([sequence.keys[kid].vector for kid in key_ids], dim=1)

    event_obj = sequence.events[target_step]
    prev_event_obj = sequence.events[target_step - 1]
    curr_kid = event_obj.key_id
    prev_kid = prev_event_obj.key_id
    curr_group = sequence.keys[curr_kid].group_id
    prev_group = sequence.keys[prev_kid].group_id
    pair_cos_replay = (sequence.keys[curr_kid].vector @ sequence.keys[prev_kid].vector).item()

    other_kids = [kid for kid in key_ids if kid not in (curr_kid, prev_kid)]
    same_with_curr = [kid for kid in other_kids if sequence.keys[kid].group_id == curr_group]
    diff_from_curr = [kid for kid in other_kids if sequence.keys[kid].group_id != curr_group]

    same_curr_cos_k = [
        (sequence.keys[kid].vector @ sequence.keys[curr_kid].vector).item() for kid in same_with_curr
    ]
    same_curr_cos_p = [
        (sequence.keys[kid].vector @ sequence.keys[prev_kid].vector).item() for kid in same_with_curr
    ]
    diff_curr_cos_k = [
        (sequence.keys[kid].vector @ sequence.keys[curr_kid].vector).item() for kid in diff_from_curr
    ]

    print(
        f"Event identity: seed={sequence.seed}, seq_id={seq_id}, step={target_step}, phase={event_obj.phase}, "
        f"key_id={curr_kid} (group {curr_group}), prev/protected_key_id={prev_kid} (group {prev_group}), "
        f"pair_cosine={fmt(pair_cos_replay)}"
    )
    print(f"Other historical keys count: {len(other_kids)} (expected 22)")
    print(
        f"  - Same group as current key (group {curr_group}): {len(same_with_curr)} keys = {same_with_curr}"
    )
    print(
        f"    max |cos(q, k) - rho| = {fmt_sci(max(abs(c - rho) for c in same_curr_cos_k))}, "
        f"cos(q, p) range = [{fmt(min(same_curr_cos_p), 6)}, {fmt(max(same_curr_cos_p), 6)}]"
    )
    diff_same_with_prev = [kid for kid in diff_from_curr if sequence.keys[kid].group_id == prev_group]
    diff_other_groups = [kid for kid in diff_from_curr if sequence.keys[kid].group_id != prev_group]
    print(
        f"  - Different group from current key: {len(diff_from_curr)} keys = {diff_from_curr}"
    )
    if curr_group != prev_group:
        print(
            f"    (split: {len(diff_same_with_prev)} keys in protected group {prev_group} = {diff_same_with_prev}, "
            f"{len(diff_other_groups)} keys in other 2 groups = {diff_other_groups})"
        )
    else:
        print(
            f"    (all {len(diff_other_groups)} keys belong to the other 3 groups, orthogonal to both k and p)"
        )
    print(f"    max |cos(q, k)| = {fmt_sci(max(abs(c) for c in diff_curr_cos_k))}")

    is_same_group = curr_group == prev_group
    if is_same_group:
        assert len(other_kids) == 22 and len(same_with_curr) == 4 and len(diff_from_curr) == 18
    else:
        assert len(other_kids) == 22 and len(same_with_curr) == 5 and len(diff_from_curr) == 17

    # Replay both methods step by step on this shared sequence.
    rule_factories = {"delta": DeltaRule, "projection": ProjectedDeltaRule}
    for method, factory in rule_factories.items():
        raw_row = raw_by_event[(method, seq_id, target_step)]
        prev_raw_row = raw_by_event.get((method, seq_id, target_step - 1))

        rule = factory()
        state = initialize(rule, key_dim=sequence.key_dim, value_dim=sequence.value_dim)
        latest_matrix = torch.zeros((sequence.value_dim, len(key_ids)), dtype=torch.float64)
        seen_mask = torch.zeros((len(key_ids),), dtype=torch.bool)

        prev_step_target_err = None
        target_res = None
        latest_after_target = None

        for ev in sequence.events:
            k_vec = sequence.keys[ev.key_id].vector
            k_col = id_to_col[ev.key_id]
            res = write(rule, state, k_vec, ev.value, ev.key_id, max_update_norm=budget)
            latest_matrix[:, k_col] = ev.value
            seen_mask[k_col] = True
            if ev.step == target_step - 1:
                prev_step_target_err = torch.linalg.vector_norm(
                    read(res.state_after, k_vec) - ev.value
                ).item()
            if ev.step == target_step:
                target_res = res
                latest_after_target = latest_matrix.clone()
                break
            state = res.state_after

        assert target_res is not None and latest_after_target is not None
        assert bool(seen_mask.all().item()), "All 24 keys must be seen before rewrite steps"

        k_vec = sequence.keys[curr_kid].vector
        p_vec = sequence.keys[prev_kid].vector
        v_curr = event_obj.value
        v_prev_latest = latest_after_target[:, id_to_col[prev_kid]]

        # Pre-write residual for current key.
        e_vec = v_curr - read(target_res.state_before, k_vec)
        e_norm = torch.linalg.vector_norm(e_vec).item()
        s_factor = math.sqrt(1.0 - rho * rho)

        # Replay metrics to confirm exact agreement with raw CSV.
        replay_target_err = torch.linalg.vector_norm(read(target_res.state_after, k_vec) - v_curr).item()
        prot_before = read(target_res.state_before, p_vec)
        prot_after = read(target_res.state_after, p_vec)
        prot_delta = target_res.applied_update @ p_vec
        replay_prot_drift = torch.linalg.vector_norm(prot_after - prot_before).item()
        replay_prot_err_before = torch.linalg.vector_norm(prot_before - v_prev_latest).item()
        replay_prot_err_after = torch.linalg.vector_norm(prot_after - v_prev_latest).item()
        prot_vec_identity_err = torch.linalg.vector_norm(
            (prot_after - v_prev_latest) - ((prot_before - v_prev_latest) + prot_delta)
        ).item()

        other_cols = [id_to_col[kid] for kid in other_kids]

        other_keys = key_matrix[:, other_cols]
        other_latest = latest_after_target[:, other_cols]
        other_before = target_res.state_before.matrix @ other_keys
        other_after = target_res.state_after.matrix @ other_keys
        other_delta = target_res.applied_update @ other_keys

        other_drifts = torch.linalg.vector_norm(other_delta, dim=0)
        other_err_before = torch.linalg.vector_norm(other_before - other_latest, dim=0)
        other_err_after = torch.linalg.vector_norm(other_after - other_latest, dim=0)
        other_vec_identity_max = torch.linalg.vector_norm(
            (other_after - other_latest) - ((other_before - other_latest) + other_delta), dim=0
        ).max().item()

        replay_other_drift = other_drifts.mean().item()
        replay_other_err = other_err_after.mean().item()

        # Compare replayed metrics against raw CSV row.
        raw_checks = {
            "pair_cosine": (pair_cos_replay, float(raw_row["pair_cosine"])),
            "candidate_norm": (target_res.candidate_norm, float(raw_row["candidate_norm"])),
            "applied_norm": (target_res.applied_norm, float(raw_row["applied_norm"])),
            "scale": (target_res.scale, float(raw_row["scale"])),
            "target_error": (replay_target_err, float(raw_row["target_error"])),
            "protected_drift": (replay_prot_drift, float(raw_row["protected_drift"])),
            "other_mean_drift": (replay_other_drift, float(raw_row["other_mean_drift"])),
            "protected_error": (replay_prot_err_after, float(raw_row["protected_error"])),
            "other_mean_error": (replay_other_err, float(raw_row["other_mean_error"])),
        }
        max_replay_raw_diff = max(abs(a - b) for a, b in raw_checks.values())
        assert max_replay_raw_diff < TOL, f"Replay vs raw mismatch: {max_replay_raw_diff}"

        # Formula substitutions & predictions.
        applied = float(raw_row["applied_norm"])
        cand = float(raw_row["candidate_norm"])
        if is_same_group and method == "projection":
            pred_cand = e_norm / s_factor
            pred_applied = min(pred_cand, budget)
            pred_target_err = max(0.0, e_norm - budget * s_factor)
            pred_prot_drift = 0.0
            pred_single_same_drift = (rho / (1.0 + rho)) * s_factor * applied
            pred_other_drift = (4.0 / 22.0) * pred_single_same_drift
            other_drift_formula_str = (
                f"(4/22)*(0.99/1.99)*sqrt(1-0.99^2)*{applied:.12f} = {pred_other_drift:.12f}"
            )
            target_formula_str = (
                f"max(0, {e_norm:.12f} - {budget:g}*sqrt(1-0.99^2)) = {pred_target_err:.12f}"
            )
            cand_formula_str = f"||e||/sqrt(1-0.99^2) = {e_norm:.12f}/{s_factor:.12f} = {pred_cand:.12f}"
            prot_drift_formula_str = "0.0 (u^T p = 0)"
        elif is_same_group and method == "delta":
            pred_cand = e_norm
            pred_applied = min(pred_cand, budget)
            pred_target_err = max(0.0, e_norm - budget)
            pred_prot_drift = rho * applied
            pred_single_same_drift = rho * applied
            pred_other_drift = (4.0 / 22.0) * pred_single_same_drift
            other_drift_formula_str = f"(4/22)*0.99*{applied:.12f} = {pred_other_drift:.12f}"
            target_formula_str = f"max(0, {e_norm:.12f} - {budget:g}) = {pred_target_err:.12f}"
            cand_formula_str = f"||e|| = {pred_cand:.12f}"
            prot_drift_formula_str = f"0.99*{applied:.12f} = {pred_prot_drift:.12f}"
        else:
            # Cross-group: c = k^T p = 0, so both delta and projection write along k.
            pred_cand = e_norm
            pred_applied = min(pred_cand, budget)
            pred_target_err = max(0.0, e_norm - budget)
            pred_prot_drift = 0.0
            pred_single_same_drift = rho * applied
            pred_other_drift = (5.0 / 22.0) * pred_single_same_drift
            other_drift_formula_str = f"(5/22)*0.99*{applied:.12f} = {pred_other_drift:.12f}"
            target_formula_str = f"max(0, {e_norm:.12f} - {budget:g}) = {pred_target_err:.12f}"
            cand_formula_str = f"||e|| = {pred_cand:.12f}"
            prot_drift_formula_str = "0.0 (k^T p = 0)"

        # Subset breakdown of other keys (same-group vs different-group).
        same_idx = [other_kids.index(kid) for kid in same_with_curr]
        diff_idx = [other_kids.index(kid) for kid in diff_from_curr]
        same_drifts = other_drifts[same_idx]
        diff_drifts = other_drifts[diff_idx]
        same_err_before = other_err_before[same_idx]
        same_err_after = other_err_after[same_idx]
        diff_err_before = other_err_before[diff_idx]
        diff_err_after = other_err_after[diff_idx]
        diff_err_delta_max = (diff_err_after - diff_err_before).abs().max().item()

        print(f"\n  [{method.upper()}] Raw StepRecord & Replay Check (max |replay - raw| = {fmt_sci(max_replay_raw_diff)}):")
        print(
            f"    key_id={raw_row['key_id']} (g={raw_row['group_id']}), prev_key_id={raw_row['prev_key_id']}, "
            f"protected_key_id={raw_row['protected_key_id']}, same_key_id={raw_row['same_key_id']}, "
            f"same_group={raw_row['same_group']}, same_group_diff_key={raw_row['same_group_diff_key']}, "
            f"cross_group={raw_row['cross_group']}, num_other_keys={raw_row['num_other_keys']}"
        )
        print(
            f"    pair_cosine     = {raw_row['pair_cosine']}\n"
            f"    pre_residual||e||= {e_norm:.16f}\n"
            f"    candidate_norm  = {raw_row['candidate_norm']}\n"
            f"    applied_norm    = {raw_row['applied_norm']}\n"
            f"    scale           = {raw_row['scale']} (was_scaled={raw_row['was_scaled']})\n"
            f"    target_error    = {raw_row['target_error']}\n"
            f"    protected_drift = {raw_row['protected_drift']}\n"
            f"    protected_error = {raw_row['protected_error']}\n"
            f"    other_mean_drift= {raw_row['other_mean_drift']}\n"
            f"    other_mean_error= {raw_row['other_mean_error']}"
        )

        print("    Formula substitutions & deviations:")
        print(
            f"      candidate_norm  : {cand_formula_str} | obs={fmt(cand)} | |diff|={fmt_sci(abs(cand - pred_cand))}"
        )
        print(
            f"      applied_norm    : min(cand, {budget:g}) = {fmt(pred_applied)} | obs={fmt(applied)} | |diff|={fmt_sci(abs(applied - pred_applied))}"
        )
        print(
            f"      target_error    : {target_formula_str} | obs={fmt(float(raw_row['target_error']))} | |diff|={fmt_sci(abs(float(raw_row['target_error']) - pred_target_err))}"
        )
        print(
            f"      protected_drift : {prot_drift_formula_str} | obs={fmt(float(raw_row['protected_drift']))} | |diff|={fmt_sci(abs(float(raw_row['protected_drift']) - pred_prot_drift))}"
        )
        print(
            f"      other_mean_drift: {other_drift_formula_str} | obs={fmt(float(raw_row['other_mean_drift']))} | |diff|={fmt_sci(abs(float(raw_row['other_mean_drift']) - pred_other_drift))}"
        )

        assert abs(cand - pred_cand) < TOL
        assert abs(applied - pred_applied) < TOL
        assert abs(float(raw_row["target_error"]) - pred_target_err) < TOL
        assert abs(float(raw_row["protected_drift"]) - pred_prot_drift) < TOL
        assert abs(float(raw_row["other_mean_drift"]) - pred_other_drift) < TOL

        print("    Readout error source verification (this-step drift vs error relative to latest truth):")
        prev_raw_terr = float(prev_raw_row["target_error"]) if prev_raw_row is not None else prev_step_target_err
        print(
            f"      Protected key p={prev_kid}:"
            f"\n        prev-step ({target_step - 1}) target_error             = {fmt(prev_raw_terr)}"
            f"\n        pre-write error ||S_before p - v_latest(p)||          = {fmt(replay_prot_err_before)} "
            f"(|diff from prev target_error| = {fmt_sci(abs(replay_prot_err_before - prev_raw_terr))})"
            f"\n        this-step drift ||S_after p - S_before p||            = {fmt(replay_prot_drift)}"
            f"\n        post-write error ||S_after p - v_latest(p)||          = {fmt(replay_prot_err_after)}"
            f"\n        vector identity ||err_after - (err_before + dS p)||   = {fmt_sci(prot_vec_identity_err)}"
            f"\n        |err_after - err_before| = {fmt_sci(abs(replay_prot_err_after - replay_prot_err_before))}, "
            f"|err_after - drift| = {fmt_sci(abs(replay_prot_err_after - replay_prot_drift))}"
        )
        assert abs(replay_prot_err_before - prev_raw_terr) < TOL
        assert prot_vec_identity_err < TOL

        same_single_drift_max_err = (same_drifts - pred_single_same_drift).abs().max().item()
        print(
            f"      Other 22 keys (vector identity max err = {fmt_sci(other_vec_identity_max)}):"
            f"\n        All 22 keys : pre_err_mean={other_err_before.mean().item():.12f}, "
            f"step_drift_mean={other_drifts.mean().item():.12f}, "
            f"post_err_mean={other_err_after.mean().item():.12f}"
            f"\n        Same-group {len(same_with_curr)} keys ({same_with_curr}): "
            f"pre_err_mean={same_err_before.mean().item():.12f}, "
            f"step_drift_mean={same_drifts.mean().item():.12f} "
            f"(pred_each={pred_single_same_drift:.12f}, max|obs-pred|={fmt_sci(same_single_drift_max_err)}), "
            f"post_err_mean={same_err_after.mean().item():.12f}"
            f"\n        Diff-group {len(diff_from_curr)} keys: "
            f"pre_err_mean={diff_err_before.mean().item():.12f}, "
            f"step_drift_mean={diff_drifts.mean().item():.6e} (max={diff_drifts.max().item():.6e}), "
            f"post_err_mean={diff_err_after.mean().item():.12f}, "
            f"max |post_err - pre_err|={fmt_sci(diff_err_delta_max)}"
        )
        assert other_vec_identity_max < TOL
        assert same_single_drift_max_err < TOL
        assert diff_drifts.max().item() < TOL
        assert diff_err_delta_max < TOL


def verify_quick_raw_and_samples() -> None:
    section("3. QUICK MODE RAW RECORD VALIDATION & PAIRED SAME-EVENT SAMPLING")
    quick_dir = ROOT / "results/review-quick"
    raw_dir = quick_dir / "raw"

    # 3A. Validate all quick raw records and recompute quick by_seed.csv from raw.
    total_raw_rows = 0
    quick_formula_rows = 0
    quick_formula_max = 0.0
    quick_formula_loc = ""
    raw_grouped: dict[tuple[str, float, float, int, str], list[dict[str, str]]] = defaultdict(list)

    for raw_path in sorted(raw_dir.glob("*.csv.gz")):
        with gzip.open(raw_path, "rt", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        total_raw_rows += len(rows)
        for r in rows:
            method = r["method"]
            rho = float(r["rho"])
            budget = float(r["max_update_norm"])
            seed = int(r["seed"])
            same = r["same_group_diff_key"] == "True"
            cross = r["cross_group"] == "True"
            raw_grouped[(method, rho, budget, seed, "all")].append(r)
            if same:
                raw_grouped[(method, rho, budget, seed, "same_group_diff_key")].append(r)
            if cross:
                raw_grouped[(method, rho, budget, seed, "cross_group")].append(r)
            if method in ("delta", "projection") and (same or cross):
                grp = "same_group_diff_key" if same else "cross_group"
                expected = geometric_drift_expected(method, grp, rho, float(r["applied_norm"]))
                err = abs(float(r["other_mean_drift"]) - expected)
                quick_formula_rows += 1
                if err > quick_formula_max:
                    quick_formula_max = err
                    quick_formula_loc = (
                        f"{raw_path.name}: method={method}, seq={r['seq_id']}, step={r['step']}, grp={grp}"
                    )

    print(f"Total raw rewrite rows across quick raw/*.csv.gz : {total_raw_rows} (expected 3072)")
    print(f"Quick per-step geometric formula rows checked    : {quick_formula_rows} (expected 1536)")
    print(f"Quick per-step formula max |observed - expected| : {fmt_sci(quick_formula_max)} at [{quick_formula_loc}]")
    assert total_raw_rows == 3072
    assert quick_formula_rows == 1536
    assert quick_formula_max < TOL

    # Cross-check quick by_seed.csv against raw aggregation.
    quick_by_seed = load_csv(quick_dir / "by_seed.csv")
    max_raw_to_byseed_diff = 0.0
    max_raw_to_byseed_loc = ""
    for row in quick_by_seed:
        k = (row["method"], float(row["rho"]), float(row["budget"]), int(row["seed"]), row["group"])
        subset = raw_grouped[k]
        assert len(subset) == int(row["count"]), f"Count mismatch for {k}"
        for m in METRICS:
            if m == "scaled_rate":
                cap = float(row["budget"])
                recomp_val = (
                    sum(1 for r in subset if float(r["candidate_norm"]) > cap + 1e-12) / len(subset)
                )
            else:
                recomp_val = math.fsum(float(r[m]) for r in subset) / len(subset)
            diff = abs(recomp_val - float(row[m]))
            if diff > max_raw_to_byseed_diff:
                max_raw_to_byseed_diff = diff
                max_raw_to_byseed_loc = f"{k}, metric={m}"
    print(
        f"Quick raw -> by_seed.csv check ({len(quick_by_seed)} rows): "
        f"max |recomputed - by_seed| = {fmt_sci(max_raw_to_byseed_diff)} ({max_raw_to_byseed_loc})"
    )
    assert max_raw_to_byseed_diff < TOL

    # Cross-check quick summary.csv against quick by_seed.csv (single seed: mean==value, std empty).
    quick_summary = load_csv(quick_dir / "summary.csv")
    assert len(quick_summary) == len(quick_by_seed) == 36
    quick_seed_map = {
        (r["method"], float(r["rho"]), float(r["budget"]), r["group"]): r for r in quick_by_seed
    }
    max_q_sum_diff = 0.0
    for srow in quick_summary:
        k = (srow["method"], float(srow["rho"]), float(srow["budget"]), srow["group"])
        brow = quick_seed_map[k]
        assert int(srow["seeds"]) == 1 and int(srow["count"]) == int(brow["count"])
        for m in METRICS:
            assert srow[m + "_std"] == "", f"Expected blank std for single-seed quick summary: {k}, {m}"
            d = abs(float(srow[m + "_mean"]) - float(brow[m]))
            if d > max_q_sum_diff:
                max_q_sum_diff = d
    print(
        f"Quick by_seed.csv -> summary.csv check ({len(quick_summary)} rows, seeds=1, blank std): "
        f"max |summary - by_seed| = {fmt_sci(max_q_sum_diff)}"
    )
    assert max_q_sum_diff < TOL

    # 3B. Load rho=0.99, seed=0 raw records and inspect paired events.
    raw_99_path = raw_dir / "rho_0.99_seed_0.csv.gz"
    with gzip.open(raw_99_path, "rt", encoding="utf-8") as f:
        rows_99 = list(csv.DictReader(f))
    raw_by_event = {
        (r["method"], int(r["seq_id"]), int(r["step"])): r
        for r in rows_99
        if r["method"] in ("delta", "projection")
    }

    # Verify quick rho=0.99, budget=2, seed=0 event counts.
    delta_99 = [r for r in rows_99 if r["method"] == "delta"]
    n_same = sum(r["same_group_diff_key"] == "True" for r in delta_99)
    n_cross = sum(r["cross_group"] == "True" for r in delta_99)
    print(
        f"\nrho_0.99_seed_0.csv.gz summary: {len(rows_99)} rows total "
        f"(256 steps/method x 4 methods; per method: same_group_diff_key={n_same}, cross_group={n_cross})"
    )
    assert len(rows_99) == 1024 and n_same + n_cross == 256

    sequences_batch = seq.generate_sequences(seed=0, rho=0.99, num_sequences=2)
    replay_and_inspect_event(
        sequences_batch=sequences_batch,
        raw_by_event=raw_by_event,
        seq_id=SAMPLE_SAME_EVENT[0],
        target_step=SAMPLE_SAME_EVENT[1],
        label="SAME-GROUP REWRITE (same_group_diff_key)",
    )
    replay_and_inspect_event(
        sequences_batch=sequences_batch,
        raw_by_event=raw_by_event,
        seq_id=SAMPLE_CROSS_EVENT[0],
        target_step=SAMPLE_CROSS_EVENT[1],
        label="CROSS-GROUP REWRITE (cross_group)",
    )


def main() -> None:
    verify_environment()
    _, recomputed, independent_counts = independent_full_recomputation()
    cross_check_summary_and_doc_code(recomputed, independent_counts)
    verify_quick_raw_and_samples()
    section("4. OVERALL VERIFICATION RESULT")
    print("ALL INDEPENDENT RECOMPUTATION, CROSS-CHECK, AND STEP-SAMPLING ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
