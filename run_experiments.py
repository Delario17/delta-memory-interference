"""Run paired CPU experiments. Each worker owns one seed and similarity."""
import argparse
import csv
import gzip
import json
import math
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from itertools import product
from pathlib import Path

import torch

import sequences as seq
from baselines import AdditiveWriteRule, DeltaRule, DiagonalIADeltaRule
from evaluation import StepRecord, evaluate_sequences, summarize_records
from projected_delta import ProjectedDeltaRule
from summarize_results import aggregate, write_table

RULES = {"additive": AdditiveWriteRule, "delta": DeltaRule,
         "diagonal_ia": DiagonalIADeltaRule, "projection": ProjectedDeltaRule}
PROFILES = {
    "quick": (seq.QUICK_RHOS, seq.QUICK_BUDGETS, seq.QUICK_SEEDS, seq.QUICK_SEQUENCES_PER_SEED),
    "full": (seq.FULL_RHOS, seq.FULL_BUDGETS, seq.FULL_SEEDS, seq.FULL_SEQUENCES_PER_SEED),
}


def run_pair(job):
    out, rho, seed, budgets, count = job
    torch.set_num_threads(1)
    batch = seq.generate_sequences(seed=seed, rho=rho, num_sequences=count)
    expected = [(s.seq_id, e.step, e.key_id) for s in batch
                for e in s.events if e.phase == "rewrite"]
    columns = [f.name for f in fields(StepRecord)]
    rows = []
    path = out / "raw" / f"rho_{rho}_seed_{seed}.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="", compresslevel=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for budget, (method, rule) in product(budgets, RULES.items()):
            records = evaluate_sequences(rule(), batch, method=method, max_update_norm=budget)
            if (len(records) != count * seq.DEFAULT_NUM_REWRITES or
                    [(r.seq_id, r.step, r.key_id) for r in records] != expected):
                raise ValueError(f"Unexpected rewrite sequence: {job}, {method}")
            for r in records:
                if not 0 <= r.applied_norm <= budget + 1e-12 or not all(
                    math.isfinite(x) for x in (r.target_error, r.protected_drift,
                    r.other_mean_drift, r.protected_error, r.other_mean_error)
                ):
                    raise ValueError(f"Invalid measurement: {r}")
                writer.writerow(vars(r)[key] for key in columns)
            for group, stats in summarize_records(records).items():
                rows.append(dict(method=method, rho=rho, budget=budget, seed=seed,
                                 group=group, **stats))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=PROFILES, required=True)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rhos, budgets, seeds, count = PROFILES[args.mode]
    out = args.output or Path("results") / args.mode
    (out / "raw").mkdir(parents=True, exist_ok=True)
    config = dict(mode=args.mode, methods=list(RULES), rhos=rhos, budgets=budgets,
                  seeds=seeds, sequences_per_seed=count, rewrites=seq.DEFAULT_NUM_REWRITES,
                  key_dim=seq.DEFAULT_KEY_DIM, value_dim=seq.DEFAULT_VALUE_DIM,
                  groups=seq.DEFAULT_NUM_GROUPS, keys_per_group=seq.DEFAULT_KEYS_PER_GROUP,
                  same_group_probability=seq.DEFAULT_SAME_GROUP_PROB,
                  python=platform.python_version(), torch=torch.__version__, dtype="float64", device="cpu")
    jobs = [(out, rho, seed, budgets, count) for rho, seed in product(rhos, seeds)]
    workers = args.workers if args.workers is not None else (1 if args.mode == "quick" else 4)
    rows = []
    if workers == 1:
        for job in jobs:
            rows.extend(run_pair(job))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, part in enumerate(pool.map(run_pair, jobs), 1):
                rows.extend(part)
                print(f"{i}/{len(jobs)} batches", flush=True)
    write_table(out / "by_seed.csv", rows)
    write_table(out / "summary.csv", aggregate(rows))
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    from plot_results import plot
    plot(out)
    print(out, sum(r["count"] for r in rows if r["group"] == "all"), "rewrites")


if __name__ == "__main__":
    main()
