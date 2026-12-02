###
## cluster_maker - analysis of data/simulated_data.csv
## Hannah Cossins - University of Bath
## December 2026
##
## Finds a plausible number of clusters for the simulated dataset using
## k-means, the elbow method and silhouette scores, then saves plots and
## the labelled data in demo_output/simulated/.
## Run from the project root:   python demo/simulated_clustering.py
###

from __future__ import annotations

import os
import sys
from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cluster_maker import run_clustering, calculate_descriptive_statistics

INPUT_PATH = os.path.join("data","simulated_data.csv")
OUTPUT_DIR = os.path.join("demo_output", "simulated")
K_VALUES = list(range(2,9))
ELBOW_K_VALUES = list(range(1,9))

def plot_feature_pairs(
        df: pd.DataFrame,
        feature_cols: List[str],
        path: str,
        title: str,
        labels: Optional[np.ndarray] = None,
    ) -> None:
    """
    Save a grid of scatter plots, one for every pair of features.

    Parameters
    ----------
    df : pandas.DataFrame
        Data containing the feature columns.
    feature_cols : list of str
        Features to plot against each other.
    path : str
        Output PNG file path.
    title : str
        Overall figure title.
    labels : ndarray or None
        Cluster labels used to colour the points; grey if None.
    """

    pairs = [(a, b) for i, a in enumerate(feature_cols) for b in feature_cols[i + 1:]]
    n_cols = 3
    n_rows = -(-len(pairs) // n_cols)                     # ceiling division
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.5 * n_rows))
    colour_args = {"c": labels, "cmap": "tab10"} if labels is not None else {"color": "grey"}

    for ax, (a, b) in zip(axes.flat, pairs):
        ax.scatter(df[a], df[b], s=12, alpha=0.8, **colour_args)
        ax.set_xlabel(a)
        ax.set_ylabel(b)
    for ax in list(axes.flat)[len(pairs):]:               # hide unused panels
        ax.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def main() -> None:
    if not os.path.exists(INPUT_PATH):
        print(f"Error: cannot find {INPUT_PATH}. Please run this script from the project root.")
        sys.exit(1)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1 Explore the raw data
    df = pd.read_csv(INPUT_PATH)
    feature_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    print(f"Loaded {len(df)} points with {len(feature_cols)} features: {', '.join(feature_cols)}\n")
    print("Descriptive statistics:")
    print(calculate_descriptive_statistics(df[feature_cols]).round(2).to_string())

    plot_feature_pairs(df, feature_cols,
                       path=os.path.join(OUTPUT_DIR, "raw_feature_pairs.png"),
                       title="Simulated data: every pair of features (before clustering)")

    # 2 Compare candidate k values (elbow + silhouette)
    print("\nComparing numbers of clusters:")
    rows = []
    for k in K_VALUES:
        result = run_clustering(
            input_path=INPUT_PATH,
            feature_cols=feature_cols,
            algorithm="sklearn_kmeans",        # 10 random restarts: more reliable than one
            k=k,
            standardise=True,
            random_state=42,
            compute_elbow=(k == K_VALUES[0]),  # elbow curve only needs computing once
            elbow_k_values=ELBOW_K_VALUES,
        )
        if result["fig_elbow"] is not None:
            result["fig_elbow"].savefig(os.path.join(OUTPUT_DIR, "elbow_curve.png"), dpi=150)
            plt.close(result["fig_elbow"])
        plt.close(result["fig_cluster"])
        rows.append({"k": k, **result["metrics"]})
        print(f"  k = {k} ... done")

    metrics_df = pd.DataFrame(rows)
    best_idx = metrics_df["silhouette"].idxmax()
    best_k = int(metrics_df.loc[best_idx, "k"])
    best_sil = metrics_df.loc[best_idx, "silhouette"]

    fig, ax = plt.subplots()
    colours = ["tab:orange" if k == best_k else "tab:blue" for k in metrics_df["k"]]
    ax.bar(metrics_df["k"], metrics_df["silhouette"], color=colours)
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score")
    ax.set_title("Silhouette score by k (best k highlighted)")
    fig.savefig(os.path.join(OUTPUT_DIR, "silhouette_scores.png"), dpi=150)
    plt.close(fig)

    # 3 Final clustering with the chosen k
    final = run_clustering(
        input_path=INPUT_PATH,
        feature_cols=feature_cols,
        algorithm="sklearn_kmeans",
        k=best_k,
        standardise=True,
        random_state=42,
        output_path=os.path.join(OUTPUT_DIR, f"simulated_clustered_k{best_k}.csv"),
    )
    final["fig_cluster"].savefig(os.path.join(OUTPUT_DIR, f"cluster_plot_k{best_k}.png"), dpi=150)
    plt.close(final["fig_cluster"])
    plot_feature_pairs(df, feature_cols,
                       path=os.path.join(OUTPUT_DIR, f"clustered_feature_pairs_k{best_k}.png"),
                       title=f"Simulated data coloured by k-means cluster (k = {best_k})",
                       labels=final["labels"])

    # 4 Report
    print("\nSummary of results")
    print("------------------")

    display_df = metrics_df.rename(columns={"k": "Clusters (k)", "inertia": "Inertia",
                                            "silhouette": "Silhouette"})
    print(display_df.round(3).to_string(index=False))

    sizes = pd.Series(final["labels"]).value_counts().sort_index()
    print(f"\nChosen number of clusters: k = {best_k}")
    print(f"  - highest silhouette score ({best_sil:.3f}): points sit well inside their own cluster")
    print("  - check elbow_curve.png: inertia should stop dropping sharply at this k")
    print(f"  - cluster sizes: {', '.join(str(n) for n in sizes)}")

    print(f"\nOutputs saved in {OUTPUT_DIR}/:",
          "  - raw_feature_pairs.png             (data before clustering)",
          "  - elbow_curve.png                   (inertia vs k)",
          "  - silhouette_scores.png             (silhouette vs k)",
          f"  - cluster_plot_k{best_k}.png               (package cluster plot, first two features)",
          f"  - clustered_feature_pairs_k{best_k}.png    (all feature pairs, coloured by cluster)",
          f"  - simulated_clustered_k{best_k}.csv        (data with cluster labels)",
          sep="\n")

if __name__ == "__main__":
    main()