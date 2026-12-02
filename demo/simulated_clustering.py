###
## cluster_maker: simulated data clustering demo
##
## This script analyses simulated_data.csv with K-means, compares
## candidate cluster counts, and visualises the solution with the best silhouette score.
## An optional CSV path can replace the default data/simulated_data.csv.
###

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from cluster_maker import (
    run_clustering,
    select_features,
    silhouette_score_sklearn,
    sklearn_kmeans,
    standardise_features,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "simulated_data.csv"
OUTPUT_DIR = Path("demo_output")
RANDOM_STATE = 42


def main(input_path: Path = DEFAULT_INPUT_PATH) -> None:
    if not input_path.is_file():
        print(f"Error: file not found: {input_path}")
        raise SystemExit(1)

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Load and standardise the numeric features for clustering.
    base = input_path.stem
    data = pd.read_csv(input_path)
    feature_cols = data.select_dtypes(include="number").columns.tolist()
    if len(feature_cols) < 2:
        print("Error: The input CSV must have at least two numeric columns.")
        raise SystemExit(1)

    features = select_features(data, feature_cols)
    X = standardise_features(features.to_numpy(dtype=float))

    # Compare candidate cluster counts using their silhouette scores.
    candidate_ks = range(2, 9)
    silhouette_scores = {}
    for k in candidate_ks:
        labels, _ = sklearn_kmeans(X, k=k, random_state=RANDOM_STATE)
        silhouette_scores[k] = silhouette_score_sklearn(X, labels)
    chosen_k = max(silhouette_scores, key=silhouette_scores.get)

    # Fit the selected solution and save the package's cluster and elbow plots.
    result = run_clustering(
        input_path=str(input_path),
        feature_cols=feature_cols,
        algorithm="sklearn_kmeans",
        k=chosen_k,
        standardise=True,
        output_path=str(OUTPUT_DIR / f"{base}_clustered.csv"),
        random_state=RANDOM_STATE,
        compute_elbow=True,
        elbow_k_values=list(range(1, 11)),
    )
    labels = result["labels"]
    elbow_inertias = result["elbow_inertias"]
    inertia_before_chosen = elbow_inertias[chosen_k - 1]
    inertia_at_chosen = elbow_inertias[chosen_k]
    inertia_after_chosen = elbow_inertias[chosen_k + 1]

    cluster_ax = result["fig_cluster"].axes[0]
    cluster_ax.set_title(f"K-means clustering with k={chosen_k}")
    result["fig_cluster"].savefig(
        OUTPUT_DIR / f"{base}_clusters_first_two_features.png",
        dpi=150,
    )
    plt.close(result["fig_cluster"])
    elbow_ax = result["fig_elbow"].axes[0]
    elbow_ax.axvline(
        chosen_k,
        color="darkorange",
        linestyle="--",
        label=f"chosen k={chosen_k}",
    )
    elbow_ax.set_title(f"Elbow curve: inertia gains taper after k={chosen_k}")
    elbow_ax.legend()
    result["fig_elbow"].savefig(
        OUTPUT_DIR / f"{base}_elbow.png",
        dpi=150,
    )
    plt.close(result["fig_elbow"])

    # Plot how the silhouette score changes across the tested k values.
    silhouette_fig, silhouette_ax = plt.subplots(figsize=(7, 4))
    bar_colors = [
        "darkorange" if k == chosen_k else "slateblue"
        for k in silhouette_scores
    ]
    bars = silhouette_ax.bar(
        list(silhouette_scores),
        list(silhouette_scores.values()),
        color=bar_colors,
    )
    silhouette_ax.set(
        xlabel="Number of clusters (k)",
        ylabel="Mean silhouette score",
        title=f"Silhouette comparison (k={chosen_k} selected)",
        xticks=list(silhouette_scores),
    )
    silhouette_ax.bar_label(bars, fmt="%.2f", padding=3)
    silhouette_ax.grid(axis="y", alpha=0.25)
    silhouette_fig.tight_layout()
    silhouette_fig.savefig(
        OUTPUT_DIR / f"{base}_silhouette_comparison.png",
        dpi=150,
    )
    plt.close(silhouette_fig)

    # Show the selected labels for every pair of input features.
    feature_pairs = list(combinations(feature_cols, 2))
    n_columns = min(3, len(feature_pairs))
    n_rows = (len(feature_pairs) + n_columns - 1) // n_columns
    pair_fig, pair_axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(5 * n_columns, 4 * n_rows),
        squeeze=False,
    )
    axes = pair_axes.ravel()
    for ax, (feature_x, feature_y) in zip(axes, feature_pairs):
        points = ax.scatter(
            data[feature_x],
            data[feature_y],
            c=labels,
            cmap="tab10",
            s=20,
            alpha=0.75,
        )
        ax.set(xlabel=feature_x, ylabel=feature_y)
        ax.grid(alpha=0.2)
    for ax in axes[len(feature_pairs):]:
        pair_fig.delaxes(ax)
    pair_fig.colorbar(
        points,
        ax=axes[:len(feature_pairs)].tolist(),
        ticks=range(chosen_k),
        label="Cluster label",
    )
    pair_fig.suptitle(f"k={chosen_k} cluster assignments across all feature pairs")
    pair_fig.savefig(OUTPUT_DIR / f"{base}_feature_pairs.png", dpi=150)
    plt.close(pair_fig)

    print(f"k={chosen_k} is selected because it has the highest tested silhouette score:")
    print(
        f"  It has the highest silhouette score for k=2-8 "
        f"({silhouette_scores[chosen_k]:.3f})."
    )
    print(
        f"  Inertia drops by {inertia_before_chosen - inertia_at_chosen:.2f} "
        f"from k={chosen_k - 1} to {chosen_k}, then by only "
        f"{inertia_at_chosen - inertia_after_chosen:.2f} "
        f"from k={chosen_k} to {chosen_k + 1}."
    )
    print(
        f"  At k={chosen_k}: inertia={result['metrics']['inertia']:.2f}, "
        f"silhouette={result['metrics']['silhouette']:.3f}."
    )
    print("Candidate silhouette scores (* marks the selected k):")
    for k, score in silhouette_scores.items():
        marker = " *" if k == chosen_k else ""
        print(f"  k={k}: {score:.3f}{marker}")
    print(f"Plots and labelled data saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cluster a simulated dataset with K-means.")
    parser.add_argument(
        "input_csv",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="input CSV path (default: data/simulated_data.csv)",
    )
    main(parser.parse_args().input_csv)
