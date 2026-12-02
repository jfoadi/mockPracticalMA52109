###
## cluster_maker: agglomerative clustering demo
##
## This script compares agglomerative linkage options and candidate cluster
## counts using silhouette scores.
## An optional CSV path can replace the default data/difficult_dataset.csv.
###

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from cluster_maker import (
    agglomerative_clustering,
    compute_inertia,
    plot_clusters_2d,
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

    data = pd.read_csv(input_path)
    feature_cols = data.select_dtypes(include="number").columns.tolist()
    if not feature_cols:
        print("Error: The input CSV must have at least one numeric column.")
        raise SystemExit(1)

    points = select_features(data, feature_cols).to_numpy(dtype=float)
    if not np.isfinite(points).all():
        print("Error: Numeric features must contain only finite values.")
        raise SystemExit(1)
    if points.shape[0] < 3:
        print("Error: At least three data rows are required to compare cluster counts.")
        raise SystemExit(1)

    OUTPUT_DIR.mkdir(exist_ok=True)
    base = input_path.stem
    X = standardise_features(points)

    # Keep k below the sample count so every silhouette score is defined.
    candidate_ks = list(range(2, min(10, X.shape[0] - 1) + 1))
    linkage_options = ("ward", "complete", "average", "single")
    silhouette_scores = {}
    inertias = {}
    candidate_results = {}
    chosen_ks = {}

    for linkage in linkage_options:
        silhouette_scores[linkage] = {}
        inertias[linkage] = {}
        candidate_results[linkage] = {}

        for k in range(1, candidate_ks[-1] + 1):
            labels, centroids = agglomerative_clustering(
                X,
                k=k,
                linkage=linkage,
            )
            candidate_results[linkage][k] = (labels, centroids)
            inertias[linkage][k] = compute_inertia(X, labels, centroids)
            if k in candidate_ks:
                silhouette_scores[linkage][k] = silhouette_score_sklearn(X, labels)

        chosen_ks[linkage] = max(
            silhouette_scores[linkage],
            key=silhouette_scores[linkage].get,
        )

    labelled_data = data.copy()
    for linkage in linkage_options:
        chosen_k = chosen_ks[linkage]
        labels, _ = candidate_results[linkage][chosen_k]
        labelled_data[f"cluster_{linkage}"] = labels
    labelled_data.to_csv(
        OUTPUT_DIR / f"{base}_clustered_all_linkages.csv",
        index=False,
    )

    # Use one shared projection so linkage plots are directly comparable.
    if X.shape[1] > 2:
        projection = PCA(n_components=2)
        plot_X = projection.fit_transform(X)
        axis_labels = ("Principal component 1", "Principal component 2")
    elif X.shape[1] == 2:
        plot_X = X
        axis_labels = (
            f"{feature_cols[0]} (standardized)",
            f"{feature_cols[1]} (standardized)",
        )
    else:
        plot_X = None

    # Save the best-scoring cluster view for each linkage.
    for linkage in linkage_options:
        chosen_k = chosen_ks[linkage]
        labels, centroids = candidate_results[linkage][chosen_k]

        if X.shape[1] == 1:
            cluster_fig, cluster_ax = plt.subplots(figsize=(8, 5))
            scatter = cluster_ax.scatter(
                np.arange(X.shape[0]),
                X[:, 0],
                c=labels,
                cmap="tab10",
                s=20,
                alpha=0.8,
            )
            cluster_ax.set(
                xlabel="Sample index",
                ylabel=f"{feature_cols[0]} (standardized)",
                title=f"{linkage.title()} linkage (k={chosen_k})",
            )
            cluster_fig.colorbar(scatter, ax=cluster_ax, label="Cluster label")
        else:
            plot_centroids = (
                projection.transform(centroids)
                if X.shape[1] > 2
                else centroids
            )
            cluster_fig, cluster_ax = plot_clusters_2d(
                plot_X,
                labels,
                centroids=plot_centroids,
                title=f"{linkage.title()} linkage (k={chosen_k})",
            )
            cluster_ax.set_xlabel(axis_labels[0])
            cluster_ax.set_ylabel(axis_labels[1])

        cluster_fig.savefig(
            OUTPUT_DIR / f"{base}_agglomerative_{linkage}_clusters.png",
            dpi=150,
        )
        plt.close(cluster_fig)

    elbow_fig, elbow_ax = plt.subplots(figsize=(8, 5))
    for linkage in linkage_options:
        elbow_ax.plot(
            list(inertias[linkage]),
            list(inertias[linkage].values()),
            marker="o",
            label=linkage.title(),
        )
    elbow_ax.set(
        xlabel="Number of clusters (k)",
        ylabel="Inertia",
        title="Inertia comparison by linkage",
        xticks=list(inertias[linkage_options[0]]),
    )
    elbow_ax.grid(alpha=0.25)
    elbow_ax.legend(title="Linkage")
    elbow_fig.tight_layout()
    elbow_fig.savefig(
        OUTPUT_DIR / f"{base}_agglomerative_elbow_comparison.png",
        dpi=150,
    )
    plt.close(elbow_fig)

    # Compare the silhouette profile for each linkage in one figure.
    silhouette_fig, silhouette_ax = plt.subplots(figsize=(8, 5))
    for linkage in linkage_options:
        line, = silhouette_ax.plot(
            list(silhouette_scores[linkage]),
            list(silhouette_scores[linkage].values()),
            marker="o",
            label=linkage.title(),
        )
        chosen_k = chosen_ks[linkage]
        silhouette_ax.scatter(
            chosen_k,
            silhouette_scores[linkage][chosen_k],
            color=line.get_color(),
            marker="*",
            s=150,
        )
    silhouette_ax.set(
        xlabel="Number of clusters (k)",
        ylabel="Mean silhouette score",
        title="Silhouette comparison by linkage (* marks each best k)",
        xticks=candidate_ks,
    )
    silhouette_ax.grid(alpha=0.25)
    silhouette_ax.legend(title="Linkage")
    silhouette_fig.tight_layout()
    silhouette_fig.savefig(
        OUTPUT_DIR / f"{base}_agglomerative_linkage_comparison.png",
        dpi=150,
    )
    plt.close(silhouette_fig)

    print("Best cluster count by linkage:")
    for linkage in linkage_options:
        chosen_k = chosen_ks[linkage]
        labels, _ = candidate_results[linkage][chosen_k]
        print(
            f"  {linkage}: k={chosen_k}, "
            f"silhouette={silhouette_scores[linkage][chosen_k]:.3f}, "
            f"cluster sizes={np.bincount(labels).tolist()}"
        )

    print(f"Plots and labelled data saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Cluster numeric CSV features using agglomerative clustering."
    )
    parser.add_argument(
        "input_csv",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="input CSV path (default: data/difficult_dataset.csv)",
    )
    main(parser.parse_args().input_csv)
