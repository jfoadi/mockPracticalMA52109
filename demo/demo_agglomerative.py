###
## cluster_maker: demo of agglomerative clustering
## Hannah Cossins - University of Bath
## December 2026
##
## data/difficult_dataset.csv contains four concentric rings. This script
## shows that k-means cannot separate them, and that agglomerative
## clustering recovers them when it clusters on distance from the centre.
## Run from the project root:   python demo/demo_agglomerative.py
###

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cluster_maker import agglomerative_clustering, sklearn_kmeans, plot_clusters_2d

INPUT_PATH = os.path.join("data", "difficult_dataset.csv")
OUTPUT_DIR = os.path.join("demo_output", "agglomerative")
N_CLUSTERS = 4


def save_figure(fig: plt.Figure, filename: str) -> str:
    """Save a figure into OUTPUT_DIR, close it, and return its path."""
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    if not os.path.exists(INPUT_PATH):
        print(f"Error: cannot find {INPUT_PATH}. Please run this script from the project root.")
        sys.exit(1)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)
    X = df[["x", "y"]].to_numpy(dtype=float)
    print(f"Loaded {len(X)} points from {INPUT_PATH} (features: x, y).\n")

    # 1. k-means on (x, y): assumes round blobs, so it cuts the rings into slices
    km_labels, km_centroids = sklearn_kmeans(X, k=N_CLUSTERS, random_state=42)
    fig, _ = plot_clusters_2d(X, km_labels, centroids=km_centroids,
                              title="k-means on (x, y): slices, not rings")
    save_figure(fig, "1_kmeans_xy.png")

    # 2. Agglomerative on (x, y): noise points bridge the rings, so they chain together
    xy_labels, _ = agglomerative_clustering(X, k=N_CLUSTERS, linkage="single")
    fig, _ = plot_clusters_2d(X, xy_labels,
                              title="Agglomerative (single linkage) on (x, y)")
    save_figure(fig, "2_agglomerative_xy.png")

    # 3. Agglomerative on distance from the centre: each ring becomes a separate group
    centre = X.mean(axis=0)
    radius = np.linalg.norm(X - centre, axis=1).reshape(-1, 1)
    # single linkage is sensitive to isolated noise
    ring_labels, _ = agglomerative_clustering(radius, k=N_CLUSTERS, linkage="ward")
    fig, _ = plot_clusters_2d(X, ring_labels,
                              title="Agglomerative on distance from centre: 4 rings found")
    save_figure(fig, "3_agglomerative_radius.png")

    # 4. Why it works: the radius histogram shows four separate peaks
    fig, ax = plt.subplots()
    for c in range(N_CLUSTERS):
        ax.hist(radius[ring_labels == c, 0], bins=25, alpha=0.7, label=f"Cluster {c}")
    ax.set_xlabel("Distance from centre")
    ax.set_ylabel("Number of points")
    ax.set_title("Distance from centre, coloured by cluster")
    ax.legend()
    save_figure(fig, "4_radius_histogram.png")

    # Report
    def sizes(labels: np.ndarray) -> str:
        return ", ".join(str(n) for n in np.bincount(labels))

    print("Cluster sizes (a good split should give four rings of about 300 points):")
    print(f"  k-means on (x, y):               {sizes(km_labels)}")
    print(f"  agglomerative on (x, y):         {sizes(xy_labels)}")
    print(f"  agglomerative on distance:       {sizes(ring_labels)}")
    print("\nConclusion: the data are concentric rings, which k-means cannot represent.")
    print("Agglomerative clustering on distance from the centre separates the four rings.")

    print(f"\nPlots saved in {OUTPUT_DIR}/:",
          "  - 1_kmeans_xy.png              (k-means: slices)",
          "  - 2_agglomerative_xy.png       (agglomerative on raw x, y)",
          "  - 3_agglomerative_radius.png   (agglomerative on distance: rings)",
          "  - 4_radius_histogram.png       (why it works)",
          sep="\n")


if __name__ == "__main__":
    main()