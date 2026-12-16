"""Plot the three-key example using the same inputs as check_projected_delta."""
from math import sqrt
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from baselines import DeltaRule
from check_projected_delta import SIMILARITIES, tensor
from memory_updates import MemoryState, read, write
from projected_delta import ProjectedDeltaRule


def measurements():
    target_key = tensor([1.0, 0.0, 0.0])
    third_key = tensor([0.0, 1 / sqrt(2), 1 / sqrt(2)])
    matrix = tensor([[0.0, 0.5, -0.5], [0.0, -0.25, 0.75]])
    residual = tensor([0.6, 0.8])
    target = matrix @ target_key + residual
    series = {}
    for name, rule in (("Delta Rule", DeltaRule()), ("Projection", ProjectedDeltaRule())):
        values = []
        for rho in SIMILARITIES:
            protected = tensor([rho, sqrt(1 - rho**2), 0.0])
            initial = MemoryState(matrix.clone(), rule.initial_auxiliary(3))
            before = write(rule, initial, protected, read(initial, protected), "B").state_after
            result = write(rule, before, target_key, target, "A", max_update_norm=2)
            values.append((result.candidate_norm,
                torch.linalg.vector_norm(result.applied_update @ protected).item(),
                torch.linalg.vector_norm(result.applied_update @ third_key).item(),
                result.applied_norm))
        series[name] = values
    return series


def main():
    series = measurements()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True)
    labels = ("Candidate update norm", "Protected-key drift", "Third-key drift")
    for i, ax in enumerate(axes):
        for name, color, marker in (("Delta Rule", "#2365ad", "o"),
                                    ("Projection", "#01836c", "D")):
            ax.plot(SIMILARITIES, [v[i] for v in series[name]], label=name,
                    color=color, marker=marker, markersize=4)
        ax.set_title(labels[i])
        ax.set_xticks(SIMILARITIES, [f"{x:g}" for x in SIMILARITIES], rotation=65, fontsize=8)
        ax.set_xlabel("Cosine similarity")
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    path = Path("results/three_keys.png")
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
