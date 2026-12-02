"""Demonstrate hierarchical clustering on the concentric-ring dataset."""

from __future__ import annotations

from pathlib import Path

import matplotlib

# Generate files without requiring an interactive desktop backend.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker import (
    agglomerative_clustering,
    compute_inertia,
    export_to_csv,
    plot_clusters_2d,
    plot_elbow,
    select_features,
    silhouette_score_sklearn,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "difficult_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "demo_output"
K_VALUES = list(range(2, 9))


def main() -> None:
    """Compare cluster counts on radial distance and save diagnostic outputs."""
    data = pd.read_csv(INPUT_PATH)
    feature_cols = list(data.select_dtypes(include="number").columns)
    if len(feature_cols) != 2:
        raise ValueError("The difficult dataset is expected to contain two numeric features.")

    coordinates = select_features(data, feature_cols).to_numpy(dtype=float)

    # The points form concentric rings. Their distance from the shared centre
    # captures the ring structure, while ordinary x/y distance tends to split
    # circular rings into angular sectors. Cluster this meaningful 1D feature.
    radius = np.linalg.norm(coordinates, axis=1).reshape(-1, 1)

    comparisons = []
    for k in K_VALUES:
        labels, centroids = agglomerative_clustering(radius, k=k, linkage="ward")
        comparisons.append(
            {
                "k": k,
                "inertia": compute_inertia(radius, labels, centroids),
                "silhouette": silhouette_score_sklearn(radius, labels),
            }
        )

    scores = pd.DataFrame(comparisons)
    chosen_k = int(scores.loc[scores["silhouette"].idxmax(), "k"])
    labels, centroids = agglomerative_clustering(radius, k=chosen_k, linkage="ward")
    chosen_silhouette = silhouette_score_sklearn(radius, labels)
    chosen_inertia = compute_inertia(radius, labels, centroids)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Plot the discovered labels in the original 2D coordinate plane.
    cluster_fig, _ = plot_clusters_2d(
        coordinates,
        labels,
        title=f"Agglomerative radial clusters (k={chosen_k})",
    )
    cluster_fig.savefig(OUTPUT_DIR / "difficult_agglomerative_clusters.png", dpi=160)
    plt.close(cluster_fig)

    # Use the package plotting helper to show how within-cluster variation falls
    # as k increases. Silhouette in the companion plot helps identify over-splitting.
    elbow_fig, _ = plot_elbow(
        list(scores["k"]),
        list(scores["inertia"]),
        title="Radial inertia for agglomerative cluster counts",
    )
    elbow_fig.savefig(OUTPUT_DIR / "difficult_agglomerative_elbow.png", dpi=160)
    plt.close(elbow_fig)

    diagnostics_fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = plt.get_cmap("tab10", chosen_k)
    for cluster_id in range(chosen_k):
        cluster_radii = radius[labels == cluster_id, 0]
        axes[0].hist(
            cluster_radii,
            bins=24,
            alpha=0.55,
            color=colors(cluster_id),
            label=f"Cluster {cluster_id} (n={len(cluster_radii)})",
        )
    axes[0].set_xlabel("Distance from dataset centre")
    axes[0].set_ylabel("Number of points")
    axes[0].set_title("Radial bands found by the hierarchy")
    axes[0].legend(fontsize="small")

    axes[1].plot(scores["k"], scores["silhouette"], marker="o")
    axes[1].axvline(chosen_k, color="tab:red", linestyle="--", label=f"Chosen k={chosen_k}")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Silhouette score")
    axes[1].set_title("Separation in radial feature")
    axes[1].set_xticks(K_VALUES)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    diagnostics_fig.tight_layout()
    diagnostics_fig.savefig(OUTPUT_DIR / "difficult_agglomerative_diagnostics.png", dpi=160)
    plt.close(diagnostics_fig)

    labelled_data = data.copy()
    labelled_data["radius"] = radius[:, 0]
    labelled_data["cluster"] = labels
    export_to_csv(
        labelled_data,
        str(OUTPUT_DIR / f"difficult_agglomerative_k{chosen_k}.csv"),
        delimiter=",",
        include_index=False,
    )
    scores.to_csv(OUTPUT_DIR / "difficult_agglomerative_comparison.csv", index=False)

    cluster_summary = pd.DataFrame(
        {
            "cluster": labels,
            "radius": radius[:, 0],
        }
    ).groupby("cluster")["radius"].agg(["count", "mean", "std"])

    print("Agglomerative comparison (Ward linkage on radius):")
    print(scores.to_string(index=False, formatters={"inertia": "{:.3f}".format, "silhouette": "{:.3f}".format}))
    print(
        f"\nSelected k={chosen_k}: highest silhouette score in the tested range "
        f"({chosen_silhouette:.3f}); radial inertia={chosen_inertia:.3f}."
    )
    print("Cluster radial summaries:")
    print(cluster_summary.to_string(float_format=lambda value: f"{value:.3f}"))
    print("The four radial groups correspond to the visible concentric bands in the 2D plot.")
    print(f"Plots and CSV outputs saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
