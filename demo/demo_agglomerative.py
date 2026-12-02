###
## cluster_maker: agglomerative clustering demo
##
## This script analyses the concentric structure in difficult_dataset.csv.
## It clusters points by their distance from the origin and compares
## candidate cluster counts using silhouette scores.
## An optional CSV path can replace the default data/difficult_dataset.csv.
###

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker import (
    agglomerative_clustering,
    compute_inertia,
    plot_clusters_2d,
    plot_elbow,
    select_features,
    silhouette_score_sklearn,
    standardise_features,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "difficult_dataset.csv"
OUTPUT_DIR = Path("demo_output")


def main(input_path: Path = DEFAULT_INPUT_PATH) -> None:
    if not input_path.is_file():
        print(f"Error: file not found: {input_path}")
        raise SystemExit(1)

    OUTPUT_DIR.mkdir(exist_ok=True)
    base = input_path.stem
    data = pd.read_csv(input_path)
    feature_cols = data.select_dtypes(include="number").columns.tolist()
    if len(feature_cols) < 2:
        print("Error: The input CSV must have at least two numeric columns.")
        raise SystemExit(1)

    # Concentric rings separate by radius, so represent each point by its distance from the origin.
    points = select_features(data, feature_cols[:2]).to_numpy(dtype=float)
    radii = np.linalg.norm(points, axis=1).reshape(-1, 1)
    radial_features = standardise_features(radii)

    candidate_ks = list(range(2, 9))
    silhouette_scores = {}
    inertias = {}
    candidate_results = {}
    for k in candidate_ks:
        labels, centroids = agglomerative_clustering(
            radial_features,
            k=k,
            linkage="ward",
        )
        candidate_results[k] = (labels, centroids)
        silhouette_scores[k] = silhouette_score_sklearn(radial_features, labels)
        inertias[k] = compute_inertia(radial_features, labels, centroids)

    chosen_k = max(silhouette_scores, key=silhouette_scores.get)
    labels, _ = candidate_results[chosen_k]

    labelled_data = data.copy()
    labelled_data["radius"] = radii[:, 0]
    labelled_data["cluster"] = labels
    labelled_data.to_csv(OUTPUT_DIR / f"{base}_clustered.csv", index=False)

    cluster_fig, _ = plot_clusters_2d(
        points,
        labels,
        title=f"Agglomerative clustering by radius (k={chosen_k})",
    )
    cluster_fig.savefig(
        OUTPUT_DIR / f"{base}_agglomerative_clusters.png",
        dpi=150,
    )
    plt.close(cluster_fig)

    # This view shows each learned cluster as a distinct band in radial space.
    radial_fig, radial_ax = plt.subplots(figsize=(8, 4))
    radial_ax.scatter(
        radii[:, 0],
        labels,
        c=labels,
        cmap="tab10",
        s=14,
        alpha=0.7,
    )
    radial_ax.set(
        xlabel="Distance from origin",
        ylabel="Agglomerative cluster",
        yticks=range(chosen_k),
        title=f"Radial feature representation (k={chosen_k})",
    )
    radial_ax.grid(axis="x", alpha=0.25)
    radial_fig.tight_layout()
    radial_fig.savefig(
        OUTPUT_DIR / f"{base}_radial_clusters.png",
        dpi=150,
    )
    plt.close(radial_fig)

    silhouette_fig, silhouette_ax = plt.subplots(figsize=(7, 4))
    bars = silhouette_ax.bar(
        candidate_ks,
        [silhouette_scores[k] for k in candidate_ks],
        color=[
            "darkorange" if k == chosen_k else "slateblue"
            for k in candidate_ks
        ],
    )
    silhouette_ax.set(
        xlabel="Number of clusters (k)",
        ylabel="Mean silhouette score",
        title=f"Silhouette comparison (k={chosen_k} selected)",
        xticks=candidate_ks,
    )
    silhouette_ax.bar_label(bars, fmt="%.2f", padding=3)
    silhouette_ax.grid(axis="y", alpha=0.25)
    silhouette_fig.tight_layout()
    silhouette_fig.savefig(
        OUTPUT_DIR / f"{base}_silhouette_comparison.png",
        dpi=150,
    )
    plt.close(silhouette_fig)

    elbow_fig, _ = plot_elbow(
        candidate_ks,
        [inertias[k] for k in candidate_ks],
        title="Agglomerative radial-feature inertia",
    )
    elbow_fig.savefig(
        OUTPUT_DIR / f"{base}_agglomerative_elbow.png",
        dpi=150,
    )
    plt.close(elbow_fig)

    print(
        f"Selected k={chosen_k} with silhouette score "
        f"{silhouette_scores[chosen_k]:.3f} in radial feature space."
    )
    print("Candidate silhouette scores (* marks the selected k):")
    for k in candidate_ks:
        marker = " *" if k == chosen_k else ""
        print(f"  k={k}: {silhouette_scores[k]:.3f}{marker}")
    print(f"Cluster sizes: {np.bincount(labels).tolist()}")
    print(f"Plots and labelled data saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cluster concentric data hierarchically.")
    parser.add_argument(
        "input_csv",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="input CSV path (default: data/difficult_dataset.csv)",
    )
    main(parser.parse_args().input_csv)
