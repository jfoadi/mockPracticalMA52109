###
## cluster_maker: demo for agglomerative clustering
## James Foadi - University of Bath
## November 2025
##
## This script shows the agglomerative module on 'difficult_dataset.csv'
## in folder 'data/'. The data are concentric rings, which k-means cannot
## separate. The demo:
##   1. clusters the raw (x, y) coordinates with k-means and with each
##      agglomerative linkage, to show why the raw data are hard;
##   2. clusters on the radial distance from the data centre with
##      agglomerative clustering (average linkage), choosing k by the
##      silhouette score, which recovers the rings.
##
## Usage (from the project root):
##   python demo/demo_agglomerative.py [input_csv]
###

from __future__ import annotations

import os
import sys
from typing import List

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Make the cluster_maker package importable when run from demo/ or the root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from cluster_maker.agglomerative import agglomerative_clustering, VALID_LINKAGES

DEFAULT_INPUT = os.path.join(PROJECT_ROOT, "data", "difficult_dataset.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "demo_output")
K_RANGE = range(2, 8)
RANDOM_STATE = 42


def load_features(input_path: str) -> np.ndarray:
    """
    Read the CSV and return the first two numeric columns as an array.
    """
    df = pd.read_csv(input_path)
    numeric_cols = [
        col for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col])
    ]
    if len(numeric_cols) < 2:
        print("Error: The input CSV must have at least two numeric columns.")
        sys.exit(1)
    X = df[numeric_cols[:2]].to_numpy(dtype=float)
    if not np.all(np.isfinite(X)):
        print("Error: The input data contain missing or infinite values.")
        sys.exit(1)
    return X


def radial_feature(X: np.ndarray) -> np.ndarray:
    """
    Distance of each point from the centre of the data, shape (n_samples, 1).

    Rings that surround a common centre become separate groups along
    this single feature.
    """
    centre = X.mean(axis=0)
    return np.linalg.norm(X - centre, axis=1).reshape(-1, 1)


def choose_k(features: np.ndarray, linkage: str) -> pd.DataFrame:
    """
    Run agglomerative clustering for each k in K_RANGE and record the
    silhouette score.
    """
    rows = []
    for k in K_RANGE:
        labels, _ = agglomerative_clustering(features, k, linkage=linkage)
        rows.append({"k": k, "silhouette_score": silhouette_score(features, labels)})
    return pd.DataFrame(rows)


def plot_clusters(ax, X: np.ndarray, labels: np.ndarray, title: str) -> None:
    ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=6)
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main(args: List[str]) -> None:
    if len(args) > 1:
        print("Usage: python demo/demo_agglomerative.py [input_csv]")
        sys.exit(1)

    input_path = args[0] if args else DEFAULT_INPUT
    if not os.path.exists(input_path):
        print(f"Error: file not found: {input_path}")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    base = os.path.splitext(os.path.basename(input_path))[0]

    X = load_features(input_path)
    r = radial_feature(X)

    # Step 1: choose k on the radial feature with the silhouette score
    print("=== Choosing k (agglomerative, average linkage, radial feature) ===")
    scores = choose_k(r, linkage="average")
    print(scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    best_k = int(scores.loc[scores["silhouette_score"].idxmax(), "k"])
    print(f"Best k by silhouette score: {best_k}")

    # Step 2: compare methods at best_k
    results = {}

    km = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE)
    results["k-means (x, y)"] = km.fit_predict(X)

    for linkage in VALID_LINKAGES:
        labels, _ = agglomerative_clustering(X, best_k, linkage=linkage)
        results[f"agglomerative {linkage} (x, y)"] = labels

    labels_radial, _ = agglomerative_clustering(r, best_k, linkage="average")
    results["agglomerative average (radius)"] = labels_radial

    # Metrics: silhouette on raw coordinates, cluster sizes, and the
    # spread of radius within each cluster (low spread = one clean ring)
    print(f"\n=== Comparison at k = {best_k} ===")
    metric_rows = []
    for name, labels in results.items():
        radius_std = np.mean([r[labels == c].std() for c in np.unique(labels)])
        metric_rows.append({
            "method": name,
            "cluster_sizes": " ".join(str(n) for n in np.bincount(labels)),
            "silhouette_xy": silhouette_score(X, labels),
            "mean_within_cluster_radius_std": radius_std,
        })
    metrics_df = pd.DataFrame(metric_rows)
    print(metrics_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    metrics_df.to_csv(os.path.join(OUTPUT_DIR, f"{base}_agglomerative_metrics.csv"), index=False)
    scores.to_csv(os.path.join(OUTPUT_DIR, f"{base}_agglomerative_k_scores.csv"), index=False)

    # Save labels from the final model
    out_df = pd.DataFrame(X, columns=["x", "y"])
    out_df["cluster"] = labels_radial
    out_df.to_csv(os.path.join(OUTPUT_DIR, f"{base}_agglomerative_clustered.csv"), index=False)

    # Plot all methods side by side
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, (name, labels) in zip(axes.ravel(), results.items()):
        plot_clusters(ax, X, labels, name)
    fig.suptitle(f"Clustering of {base} with k = {best_k}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, f"{base}_agglomerative_comparison.png"), dpi=150)
    plt.close(fig)

    # Plot silhouette score against k
    plt.figure()
    plt.bar(scores["k"], scores["silhouette_score"])
    plt.xlabel("k")
    plt.ylabel("Silhouette score")
    plt.title("Agglomerative (average linkage, radius): silhouette vs k")
    plt.savefig(os.path.join(OUTPUT_DIR, f"{base}_agglomerative_silhouette.png"), dpi=150)
    plt.close()

    print("\nDemo completed.")
    print(f"Outputs saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main(sys.argv[1:])
