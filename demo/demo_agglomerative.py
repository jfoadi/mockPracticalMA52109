###
## cluster_maker: agglomerative clustering demo on data/difficult_dataset.csv
###
"""
Show that cluster_maker's agglomerative_clustering finds the structure in
data/difficult_dataset.csv.

The data are four noisy concentric rings. The script:
  1. plots the raw data;
  2. clusters the raw (x, y) points and shows why that fails;
  3. clusters on each point's distance from the centre instead, choosing
     the number of clusters by silhouette score;
  4. checks the result does not depend on the linkage used;
  5. prints a conclusion and saves all plots in demo_output/agglomerative/.

Usage (from the project root):
    python demo/demo_agglomerative.py
    python demo/demo_agglomerative.py path/to/other.csv
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score

from cluster_maker import (
    agglomerative_clustering,
    select_features,
    silhouette_score_sklearn,
    plot_clusters_2d,
    plot_silhouette_scores,
    save_figure,
    print_header,
)

DEFAULT_INPUT = os.path.join("data", "difficult_dataset.csv")
OUTPUT_DIR = os.path.join("demo_output", "agglomerative")
FEATURE_COLS = ["x", "y"]
K_VALUES = list(range(2, 8))
LINKAGES = ["ward", "average", "complete", "single"]


# ----------------------------------------------------------------------
# Computation
# ----------------------------------------------------------------------

def load_points(input_path: str) -> np.ndarray:
    """
    Load the x and y columns of the CSV as an (n_samples, 2) array.

    Exits with a clear message if the file or the columns are missing.
    """
    if not os.path.exists(input_path):
        print(f"Error: file not found: {input_path}")
        print("Run this script from the project root, or pass the csv path.")
        sys.exit(1)
    df = pd.read_csv(input_path)
    try:
        return select_features(df, FEATURE_COLS).to_numpy(dtype=float)
    except (KeyError, TypeError) as err:
        print(f"Error: {err}")
        print(f"The csv needs numeric columns {FEATURE_COLS}.")
        sys.exit(1)


def radius_feature(X: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """
    Distance of each point from the given centre, as an (n, 1) array.

    For rings around a common centre this is the feature that separates
    them: points on the same ring share a radius whatever their angle.
    """
    return np.linalg.norm(X - centre, axis=1).reshape(-1, 1)


def fit_circle_centre(P: np.ndarray) -> np.ndarray:
    """
    Least-squares centre of a circle through the points P.

    Uses x^2 + y^2 = 2ax + 2by + c, which is linear in (a, b, c);
    (a, b) is the centre.
    """
    A = np.column_stack([2 * P, np.ones(len(P))])
    b = (P ** 2).sum(axis=1)
    return np.linalg.lstsq(A, b, rcond=None)[0][:2]


def refine_centre(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Average of the circle centres fitted to each cluster (ring)."""
    return np.mean(
        [fit_circle_centre(X[labels == c]) for c in np.unique(labels)], axis=0
    )


def order_by_radius(labels: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Relabel clusters so 0 is the innermost ring, 1 the next, and so on."""
    means = [r[labels == c].mean() for c in range(labels.max() + 1)]
    new_label = {old: new for new, old in enumerate(np.argsort(means))}
    return np.array([new_label[c] for c in labels])


def silhouette_by_k(r: np.ndarray, k_values: List[int]) -> Dict[int, float]:
    """Silhouette score of ward agglomerative clustering on r for each k."""
    return {
        k: silhouette_score_sklearn(r, agglomerative_clustering(r, k)[0])
        for k in k_values
    }


def ring_spacing(X: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    """
    Return (largest gap within a ring, smallest gap between neighbouring rings).

    The gap within a ring is the longest edge of its minimum spanning tree,
    i.e. the biggest jump needed to walk along the ring point by point.
    If this is larger than the gap between rings, no method that works on
    raw (x, y) distances can keep the rings apart.
    """
    k = labels.max() + 1
    within = max(
        minimum_spanning_tree(cdist(X[labels == c], X[labels == c])).max()
        for c in range(k)
    )
    between = min(
        cdist(X[labels == c], X[labels == c + 1]).min() for c in range(k - 1)
    )
    return float(within), float(between)


# ----------------------------------------------------------------------
# Plots and output
# ----------------------------------------------------------------------

def raw_data_plot(X: np.ndarray):
    """Scatter plot of the raw data with equal axes, so rings look round."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(X[:, 0], X[:, 1], s=5, color="steelblue")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Raw data")
    fig.tight_layout()
    return fig


def radius_histogram(r: np.ndarray, labels: np.ndarray):
    """Histogram of distance from centre, coloured by cluster."""
    fig, ax = plt.subplots()
    cmap = plt.get_cmap("tab10")
    for c in range(labels.max() + 1):
        ax.hist(r[labels == c, 0], bins=25, color=cmap(c), label=f"cluster {c}")
    ax.set_xlabel("Distance from centre")
    ax.set_ylabel("Number of points")
    ax.set_title("Each cluster is one band of distance (one ring)")
    ax.legend()
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main(args: List[str]) -> None:
    """Run the full demo and save all outputs."""
    if len(args) > 1:
        print("Usage: python demo/demo_agglomerative.py [input_csv]")
        sys.exit(1)
    input_path = args[0] if args else DEFAULT_INPUT
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    X = load_points(input_path)

    print_header("1. The data")
    print(f"{input_path}: {X.shape[0]} points in 2D.")
    print("The plot shows four noisy rings around a common centre.")
    save_figure(raw_data_plot(X), OUTPUT_DIR, "01_raw_data.png", verbose=True)

    print_header("2. Agglomerative clustering on raw (x, y)")
    for linkage in ("ward", "single"):
        labels, centroids = agglomerative_clustering(X, 4, linkage=linkage)
        sil = silhouette_score_sklearn(X, labels)
        print(f"  {linkage:<7} linkage: sizes {np.bincount(labels).tolist()}, "
              f"silhouette {sil:.3f}")
        fig, _ = plot_clusters_2d(X, labels, centroids=centroids,
                                  title=f"{linkage} linkage on raw (x, y), k = 4")
        save_figure(fig, OUTPUT_DIR, f"02_raw_xy_{linkage}.png", verbose=True)
    print("Neither finds the rings: ward cuts them into wedges, and single")
    print("linkage puts almost everything in one cluster.")

    print_header("3. Agglomerative clustering on distance from centre")
    # First guess at the centre: the middle of the data's bounding box
    centre = (X.min(axis=0) + X.max(axis=0)) / 2
    r = radius_feature(X, centre)
    scores = silhouette_by_k(r, K_VALUES)
    for k, s in scores.items():
        print(f"  k = {k}: silhouette {s:.3f}")
    best_k = max(scores, key=scores.get)
    fig, _ = plot_silhouette_scores(
        scores, best_k=best_k,
        title=f"Agglomerative on distance from centre (best k = {best_k})")
    save_figure(fig, OUTPUT_DIR, "03_silhouette_by_k.png", verbose=True)

    # Refine the centre by fitting a circle to each ring, then re-cluster
    labels, _ = agglomerative_clustering(r, best_k)
    centre = refine_centre(X, labels)
    r = radius_feature(X, centre)
    labels, _ = agglomerative_clustering(r, best_k)
    labels = order_by_radius(labels, r)
    print(f"  centre of the rings (circle fit): ({centre[0]:.3f}, {centre[1]:.3f})")
    print(f"  final silhouette with k = {best_k}: "
          f"{silhouette_score_sklearn(r, labels):.3f}")
    fig, _ = plot_clusters_2d(X, labels,
                              title=f"Agglomerative on distance from centre, k = {best_k}")
    fig.axes[0].set_aspect("equal")
    save_figure(fig, OUTPUT_DIR, "04_final_clusters.png", verbose=True)
    save_figure(radius_histogram(r, labels), OUTPUT_DIR, "05_radius_histogram.png",
                verbose=True)

    print_header("4. Does the result depend on the linkage?")
    agreement = {}
    for linkage in LINKAGES:
        other, _ = agglomerative_clustering(r, best_k, linkage=linkage)
        agreement[linkage] = adjusted_rand_score(labels, other)
        print(f"  {linkage:<8} agreement with ward: "
              f"{agreement[linkage]:.3f} (1 = identical)")
    agreeing = [name for name, a in agreement.items() if a > 0.95]

    within, between = ring_spacing(X, labels)
    print_header(f"Conclusion: the data has {best_k} clusters (rings)")
    print(f"- Silhouette on distance from centre peaks at k = {best_k} "
          f"({scores[best_k]:.3f}), compared with "
          f"{silhouette_score_sklearn(X, agglomerative_clustering(X, best_k)[0]):.3f} "
          "on raw (x, y).")
    print(f"- Cluster sizes: {np.bincount(labels).tolist()}")
    for c in range(best_k):
        rc = r[labels == c, 0]
        print(f"    ring {c}: distance from centre {rc.mean():.2f} +/- {rc.std():.2f}")
    print(f"- {len(agreeing)} of {len(LINKAGES)} linkages ({', '.join(agreeing)}) "
          "give essentially the same clusters (agreement > 0.95).")
    print(f"- Why raw (x, y) fails: points on the same ring can be {within:.2f} "
          f"apart, but neighbouring rings come within {between:.2f} of each "
          "other, so distance in (x, y) cannot tell the rings apart.")
    print(f"\nAll outputs are in {OUTPUT_DIR} - start with 04_final_clusters.png")


if __name__ == "__main__":
    main(sys.argv[1:])
