"""Give each seed equal weight within each method and condition."""
import csv
from collections import defaultdict
from statistics import fmean, stdev

METRICS = ("target_error", "protected_drift", "other_mean_drift", "protected_error",
           "other_mean_error", "applied_norm", "scaled_rate")


def aggregate(rows):
    keys = ("method", "rho", "budget", "group")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    result = []
    for key, cells in groups.items():
        stats = dict(zip(keys, key), seeds=len(cells), count=sum(c["count"] for c in cells))
        for metric in METRICS:
            values = [c[metric] for c in cells]
            stats[metric + "_mean"] = fmean(values)
            stats[metric + "_std"] = stdev(values) if len(values) > 1 else None
        result.append(stats)
    return result


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
