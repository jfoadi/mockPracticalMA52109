"""Explore plausible K-means clusterings in the simulated four-feature dataset."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

# Use a file-based backend so the script works without a desktop GUI.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from cluster_maker import (
    compute_inertia,
    export_to_csv,
    plot_clusters_2d,
    plot_elbow,
    select_features,
    silhouette_score_sklearn,
    sklearn_kmeans,
    standardise_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "simulated_data.csv"
OUTPUT_DIR = PROJECT_ROOT / "demo_output"
K_VALUES = list(range(2, 9))
RANDOM_STATE = 42


def main() -> None:
    """Compare k values, select a plausible solution, and save diagnostic plots."""
    data = pd.read_csv(INPUT_PATH)
    feature_cols = list(data.select_dtypes(include="number").columns)
    if len(feature_cols) < 2:
        raise ValueError("The dataset must contain at least two numeric features.")

    # Standardisation prevents features with larger numeric scales from dominating
    # Euclidean distances used by K-means.
    X = standardise_features(select_features(data, feature_cols).to_numpy(dtype=float))

    # Compare internal quality scores across a modest range; silhouette is higher
    # when points are close to their own cluster and separated from other clusters.
    results = []
    for k in K_VALUES:
        labels, centroids = sklearn_kmeans(X, k=k, random_state=RANDOM_STATE)
        results.append(
            {
                "k": k,
                "inertia": compute_inertia(X, labels, centroids),
                "silhouette": silhouette_score_sklearn(X, labels),
            }
        )

    scores = pd.DataFrame(results)
    chosen_k = int(scores.loc[scores["silhouette"].idxmax(), "k"])
    labels, centroids = sklearn_kmeans(X, k=chosen_k, random_state=RANDOM_STATE)
    chosen_silhouette = silhouette_score_sklearn(X, labels)
    chosen_inertia = compute_inertia(X, labels, centroids)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Package-provided cluster plot (first two standardised features).
    cluster_fig, _ = plot_clusters_2d(
        X,
        labels,
        centroids=centroids,
        title=f"Simulated data: K-means clusters (k={chosen_k})",
    )
    cluster_fig.savefig(OUTPUT_DIR / "simulated_clusters.png", dpi=160)
    plt.close(cluster_fig)

    # Package-provided elbow plot, paired with a matplotlib silhouette comparison.
    elbow_fig, _ = plot_elbow(
        list(scores["k"]),
        list(scores["inertia"]),
        title="Inertia across candidate cluster counts",
    )
    elbow_fig.savefig(OUTPUT_DIR / "simulated_elbow.png", dpi=160)
    plt.close(elbow_fig)

    # Show both feature pairs so structure beyond the package's first-two-feature
    # projection is visible, alongside the score used to choose k.
    diagnostics_fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    cluster_cmap = plt.get_cmap("tab10", chosen_k)
    if len(feature_cols) >= 4:
        pair_indices = [(0, 1), (2, 3)]
    elif len(feature_cols) == 3:
        pair_indices = [(0, 1), (0, 2)]
    else:
        pair_indices = [(0, 1), (0, 1)]
    for ax, (first, second) in zip(axes[:2], pair_indices):
        points = ax.scatter(
            data[feature_cols[first]],
            data[feature_cols[second]],
            c=labels,
            cmap=cluster_cmap,
            vmin=-0.5,
            vmax=chosen_k - 0.5,
            alpha=0.8,
            s=22,
        )
        ax.set_xlabel(feature_cols[first])
        ax.set_ylabel(feature_cols[second])
        ax.set_title(f"Clusters in {feature_cols[first]} / {feature_cols[second]}")
    cluster_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markerfacecolor=cluster_cmap(cluster_id),
            markeredgecolor="none",
            label=f"Cluster {cluster_id}",
        )
        for cluster_id in range(chosen_k)
    ]

    axes[2].plot(scores["k"], scores["silhouette"], marker="o")
    axes[2].axvline(chosen_k, color="tab:red", linestyle="--", label=f"Chosen k={chosen_k}")
    axes[2].set_xlabel("Number of clusters (k)")
    axes[2].set_ylabel("Silhouette score")
    axes[2].set_title("Cluster separation")
    axes[2].set_xticks(K_VALUES)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    diagnostics_fig.suptitle("Feature projections and candidate quality")
    diagnostics_fig.legend(
        handles=cluster_handles,
        loc="lower center",
        ncol=min(chosen_k, 6),
        title="Feature plot labels",
    )
    diagnostics_fig.tight_layout(rect=(0, 0.12, 1, 0.94))
    diagnostics_fig.savefig(OUTPUT_DIR / "simulated_diagnostics.png", dpi=160)
    plt.close(diagnostics_fig)

    labelled_data = data.copy()
    labelled_data["cluster"] = labels
    export_to_csv(
        labelled_data,
        os.fspath(OUTPUT_DIR / f"simulated_data_clustered_k{chosen_k}.csv"),
        delimiter=",",
        include_index=False,
    )
    scores.to_csv(OUTPUT_DIR / "simulated_k_comparison.csv", index=False)

    print("Candidate K-means results (features standardised):")
    print(scores.to_string(index=False, formatters={"inertia": "{:.3f}".format, "silhouette": "{:.3f}".format}))
    print(
        f"\nSelected k={chosen_k}: highest silhouette score in the tested range "
        f"({chosen_silhouette:.3f}); inertia={chosen_inertia:.3f}."
    )
    print("A plausible separation is supported by the score comparison and saved feature projections.")
    print(f"Plots and CSV outputs saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
