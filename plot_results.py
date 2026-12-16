"""Plot same-group rewrites from a saved summary."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STYLES = {
    "additive": ("Additive", "#707987", "s"),
    "delta": ("Delta Rule", "#2365ad", "o"),
    "diagonal_ia": ("Diagonal IA", "#d57814", "^"),
    "projection": ("Projection", "#01836c", "D"),
}
PANELS = [("target_error", "Target error"), ("protected_drift", "Protected-key drift"),
          ("other_mean_drift", "Mean drift of other keys")]


def plot(out):
    with (out / "summary.csv").open(encoding="utf-8") as stream:
        data = [r for r in csv.DictReader(stream) if r["group"] == "same_group_diff_key"]
    budgets = sorted({float(r["budget"]) for r in data})
    fig, axes = plt.subplots(len(budgets), 3, figsize=(12, 3 * len(budgets) + 1),
                             squeeze=False, sharex=True, sharey="col")
    for i, budget in enumerate(budgets):
        for j, (metric, title) in enumerate(PANELS):
            ax = axes[i, j]
            for method, (label, color, marker) in STYLES.items():
                cells = sorted((r for r in data if float(r["budget"]) == budget
                                and r["method"] == method), key=lambda r: float(r["rho"]))
                x = [float(r["rho"]) for r in cells]
                y = [float(r[metric + "_mean"]) for r in cells]
                err = [float(r[metric + "_std"] or 0) for r in cells]
                ax.errorbar(x, y, yerr=err, label=label, color=color, marker=marker,
                            ms=4, lw=1.6, capsize=2, elinewidth=1, markerfacecolor="white")
            if i == 0:
                ax.set_title(title, fontsize=12)
            if j == 0:
                ax.set_ylabel(f"Budget {budget:g}", fontweight="bold")
            ax.grid(axis="y", alpha=.22)
            ax.spines[["top", "right"]].set_visible(False)
            ticks = sorted({float(r["rho"]) for r in data})
            ax.set_xticks(ticks, [f"{v:g}" for v in ticks], rotation=65, ha="right",
                          fontsize=8)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.supxlabel("Within-group cosine similarity", fontsize=11)
    fig.tight_layout(rect=(0, .035, 1, 1 - .5 / fig.get_figheight()))
    fig.savefig(out / "main.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)
