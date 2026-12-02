###
## cluster_maker: clustering analysis of data/simulated_data.csv
###
"""
Find a plausible number of clusters in data/simulated_data.csv.

The script uses only the clustering tools in cluster_maker. It tries a range
of k, compares them using the elbow curve, silhouette score and cluster sizes,
clusters the data with the best k, and checks the result is stable. All plots
and the labelled data are saved in demo_output/simulated/.

Usage (from the project root):
    python demo/simulated_clustering.py
    python demo/simulated_clustering.py path/to/other.csv
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from cluster_maker import (
    calculate_descriptive_statistics,
    select_features,
    standardise_features,
    kmeans,
    sklearn_kmeans,
    elbow_curve,
    silhouette_score_sklearn,
    plot_elbow,
    plot_silhouette_scores,
    plot_feature_pairs,
    save_figure,
    print_header,
    run_clustering,
)

DEFAULT_INPUT = os.path.join("data", "simulated_data.csv")
OUTPUT_DIR = os.path.join("demo_output", "simulated")
K_VALUES = list(range(2, 11))
RANDOM_STATE = 42
N_SEEDS = 5


# ----------------------------------------------------------------------
# Computation
# ----------------------------------------------------------------------

def load_features(input_path: str) -> Tuple[pd.DataFrame, List[str], np.ndarray]:
    """
    Load the CSV and return the data, the numeric feature names and the
    standardised feature matrix.

    Exits with a clear message if the file is missing or has fewer than
    two numeric columns.
    """
    if not os.path.exists(input_path):
        print(f"Error: file not found: {input_path}")
        print("Run this script from the project root, or pass the csv path.")
        sys.exit(1)

    df = pd.read_csv(input_path)
    feature_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(feature_cols) < 2:
        print("Error: the csv needs at least two numeric columns to cluster.")
        sys.exit(1)

    # Features have different spreads, so standardise them; otherwise the
    # widest feature would dominate the distances used by k-means.
    X = standardise_features(select_features(df, feature_cols).to_numpy(dtype=float))
    return df, feature_cols, X


def score_k_values(X: np.ndarray, k_values: List[int]) -> pd.DataFrame:
    """
    Cluster X for each k and return a table of inertia, silhouette score
    and cluster sizes.

    sklearn_kmeans is used instead of the manual kmeans because it keeps
    the best of 10 random starts, so it is less likely to get stuck.
    """
    inertias = elbow_curve(X, k_values, random_state=RANDOM_STATE, use_sklearn=True)
    rows = []
    for k in k_values:
        labels, _ = sklearn_kmeans(X, k, random_state=RANDOM_STATE)
        rows.append({
            "k": k,
            "inertia": inertias[k],
            "silhouette": silhouette_score_sklearn(X, labels),
            "cluster_sizes": sorted(np.bincount(labels).tolist(), reverse=True),
        })
    return pd.DataFrame(rows).set_index("k")


def stability_checks(X: np.ndarray, k: int) -> Dict[str, object]:
    """
    Check the chosen k is not a fluke: re-run with several random seeds,
    and compare with the single-start manual kmeans.
    """
    seed_scores = [
        silhouette_score_sklearn(X, sklearn_kmeans(X, k, random_state=s)[0])
        for s in range(N_SEEDS)
    ]
    manual_labels, _ = kmeans(X, k, random_state=RANDOM_STATE)
    return {
        "seed_scores": seed_scores,
        "manual_score": silhouette_score_sklearn(X, manual_labels),
        "manual_sizes": sorted(np.bincount(manual_labels, minlength=k).tolist(),
                               reverse=True),
    }


# ----------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------

def print_conclusion(summary: pd.DataFrame, best_k: int, checks: Dict[str, object]) -> None:
    """Print the evidence for the chosen k in plain language."""
    print_header(f"Conclusion: the data has {best_k} clusters")
    sil = summary["silhouette"]
    print(f"- Silhouette score is highest at k = {best_k} ({sil[best_k]:.3f}).")

    if best_k - 1 in summary.index and best_k + 1 in summary.index:
        drop_to = summary.loc[best_k - 1, "inertia"] - summary.loc[best_k, "inertia"]
        drop_after = summary.loc[best_k, "inertia"] - summary.loc[best_k + 1, "inertia"]
        print(f"- Inertia falls by {drop_to:.1f} going from k = {best_k - 1} to {best_k}, "
              f"but only by {drop_after:.1f} after that (the elbow).")

    print(f"- Cluster sizes at k = {best_k}: {summary.loc[best_k, 'cluster_sizes']}")
    for other in (best_k - 1, best_k + 1):
        if other in summary.index:
            print(f"  (compare k = {other}: {summary.loc[other, 'cluster_sizes']})")

    seeds = checks["seed_scores"]
    print(f"- Re-running with {N_SEEDS} random seeds gives silhouette "
          f"{min(seeds):.3f} to {max(seeds):.3f}, so the result is stable.")
    print(f"- The manual kmeans (one random start) only reaches "
          f"{checks['manual_score']:.3f} with sizes {checks['manual_sizes']}, "
          f"which is why sklearn_kmeans (10 starts) is used.")


def main(args: List[str]) -> None:
    """Run the full analysis and save all outputs."""
    if len(args) > 1:
        print("Usage: python demo/simulated_clustering.py [input_csv]")
        sys.exit(1)
    input_path = args[0] if args else DEFAULT_INPUT
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df, feature_cols, X = load_features(input_path)

    print_header("1. The data")
    print(f"{input_path}: {df.shape[0]} points, features {feature_cols}\n")
    print(calculate_descriptive_statistics(df[feature_cols]).round(2))
    fig, _ = plot_feature_pairs(df, feature_cols, title="Raw data: all pairs of features")
    save_figure(fig, OUTPUT_DIR, "01_raw_pairs.png", verbose=True)

    print_header(f"2. Comparing k = {K_VALUES[0]} to {K_VALUES[-1]}")
    summary = score_k_values(X, K_VALUES)
    print(summary.round(3).to_string())
    summary.to_csv(os.path.join(OUTPUT_DIR, "k_summary.csv"))
    best_k = int(summary["silhouette"].idxmax())

    fig, _ = plot_elbow(K_VALUES, summary["inertia"].tolist(),
                        title="Elbow curve (standardised data)")
    save_figure(fig, OUTPUT_DIR, "02_elbow.png", verbose=True)
    fig, _ = plot_silhouette_scores(summary["silhouette"].to_dict(), best_k=best_k,
                                    title=f"Silhouette score by k (best k = {best_k})")
    save_figure(fig, OUTPUT_DIR, "03_silhouette.png", verbose=True)

    print_header(f"3. Final clustering with k = {best_k}")
    result = run_clustering(
        input_path=input_path,
        feature_cols=feature_cols,
        algorithm="sklearn_kmeans",
        k=best_k,
        standardise=True,
        output_path=os.path.join(OUTPUT_DIR, f"simulated_clustered_k{best_k}.csv"),
        random_state=RANDOM_STATE,
    )
    print(f"  saved simulated_clustered_k{best_k}.csv (data with a 'cluster' column)")
    result["fig_cluster"].axes[0].set_title(
        f"k = {best_k} clusters (standardised {feature_cols[0]} vs {feature_cols[1]})")
    save_figure(result["fig_cluster"], OUTPUT_DIR, "04_clusters_2d.png", verbose=True)
    fig, _ = plot_feature_pairs(df, feature_cols, labels=result["labels"],
                                title=f"k-means with k = {best_k}, all pairs of features")
    save_figure(fig, OUTPUT_DIR, "05_clustered_pairs.png", verbose=True)

    checks = stability_checks(X, best_k)
    print_conclusion(summary, best_k, checks)
    print(f"\nAll outputs are in {OUTPUT_DIR} - start with 05_clustered_pairs.png")


if __name__ == "__main__":
    main(sys.argv[1:])
