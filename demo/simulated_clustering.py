from __future__ import annotations

import os
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cluster_maker.data_analyser import (
    calculate_descriptive_statistics,
    calculate_correlation,
)
from cluster_maker.preprocessing import select_features, standardise_features
from cluster_maker.algorithms import sklearn_kmeans
from cluster_maker.evaluation import (
    compute_inertia,
    silhouette_score_sklearn,
    elbow_curve,
)
from cluster_maker.plotting_clustered import plot_clusters_2d, plot_elbow
from cluster_maker.data_exporter import export_to_csv

DATA_PATH = os.path.join("data", "simulated_data.csv")
OUTPUT_DIR = os.path.join("demo_output", "simulated_clustering")
RANDOM_STATE = 42


def plot_silhouette_scores(
    k_values: List[int],
    scores: List[float],
    best_k: int,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colours = ["tab:orange" if k == best_k else "tab:blue" for k in k_values]
    ax.bar(k_values, scores, color=colours, edgecolor="black", alpha=0.85)
    ax.plot(k_values, scores, color="black", marker="o", linestyle="--", linewidth=1.2)
    ax.set_xticks(k_values)
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score")
    ax.set_title(f"Silhouette Score Across k (Selected k = {best_k})")
    ax.grid(axis="y", alpha=0.4)
    fig.tight_layout()
    return fig


def plot_pairwise_clusters(
    X: np.ndarray,
    labels: np.ndarray,
    feature_names: List[str],
    best_k: int,
) -> plt.Figure:
    n_features = X.shape[1]
    fig, axes = plt.subplots(
        n_features, n_features, figsize=(3.2 * n_features, 3.2 * n_features)
    )
    if n_features == 1:
        axes = np.array([[axes]])

    for i in range(n_features):
        for j in range(n_features):
            ax = axes[i, j]
            if i == j:
                for cluster_id in np.unique(labels):
                    ax.hist(
                        X[labels == cluster_id, i],
                        bins=15,
                        alpha=0.6,
                        label=f"C{cluster_id}",
                    )
                if i == 0:
                    ax.legend(fontsize=8)
            else:
                ax.scatter(
                    X[:, j],
                    X[:, i],
                    c=labels,
                    cmap="tab10",
                    s=18,
                    alpha=0.8,
                )
            if i == n_features - 1:
                ax.set_xlabel(feature_names[j], fontsize=9)
            if j == 0:
                ax.set_ylabel(feature_names[i], fontsize=9)

    fig.suptitle(f"Pairwise Feature Projections (k = {best_k})", y=1.01, fontsize=12)
    fig.tight_layout()
    return fig


def plot_cluster_sizes(labels: np.ndarray, best_k: int) -> plt.Figure:
    unique_labels, counts = np.unique(labels, return_counts=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(unique_labels, counts, color="teal", edgecolor="black", alpha=0.85)
    for lbl, cnt in zip(unique_labels, counts):
        ax.text(lbl, cnt + max(counts) * 0.02, str(cnt), ha="center", va="bottom")
    ax.set_xticks(unique_labels)
    ax.set_xlabel("Cluster label")
    ax.set_ylabel("Number of samples")
    ax.set_title(f"Cluster Size Distribution (k = {best_k})")
    ax.grid(axis="y", alpha=0.4)
    fig.tight_layout()
    return fig


def main() -> None:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Load and inspect dataset
    df = pd.read_csv(DATA_PATH)
    numeric_cols = [
        col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])
    ]
    if len(numeric_cols) < 2:
        raise ValueError("Dataset must contain at least two numeric feature columns.")

    print(f"Loaded {DATA_PATH} with shape {df.shape}")
    print(f"Numeric features used: {numeric_cols}\n")
    print("Descriptive statistics:")
    print(calculate_descriptive_statistics(df[numeric_cols]))
    print("\nFeature correlation matrix:")
    print(calculate_correlation(df[numeric_cols]))

    # 2. Preprocess features using cluster_maker
    X_df = select_features(df, numeric_cols)
    X_scaled = standardise_features(X_df.to_numpy(dtype=float))

    # 3. Elbow analysis (k = 1..8)
    elbow_k_values = list(range(1, 9))
    elbow_inertias = elbow_curve(
        X_scaled,
        k_values=elbow_k_values,
        random_state=RANDOM_STATE,
        use_sklearn=True,
    )
    fig_elbow, _ = plot_elbow(
        elbow_k_values,
        [elbow_inertias[k] for k in elbow_k_values],
        title="Elbow Curve for simulated_data.csv",
    )
    fig_elbow.savefig(os.path.join(OUTPUT_DIR, "elbow_curve.png"), dpi=150)
    plt.close(fig_elbow)

    # 4. Evaluate candidate k = 2..8 using inertia and silhouette score
    candidate_k = list(range(2, 9))
    metrics_rows = []
    results_by_k = {}

    print("\n=== Evaluating candidate k values ===")
    for k in candidate_k:
        labels, centroids = sklearn_kmeans(X_scaled, k=k, random_state=RANDOM_STATE)
        inertia = compute_inertia(X_scaled, labels, centroids)
        silhouette = silhouette_score_sklearn(X_scaled, labels)
        metrics_rows.append({"k": k, "inertia": inertia, "silhouette": silhouette})
        results_by_k[k] = (labels, centroids)
        print(f"k = {k}: inertia = {inertia:.2f}, silhouette = {silhouette:.4f}")

    metrics_df = pd.DataFrame(metrics_rows)
    export_to_csv(
        metrics_df,
        os.path.join(OUTPUT_DIR, "simulated_metrics.csv"),
        include_index=False,
    )

    # 5. Select optimal k by highest silhouette score
    best_row = metrics_df.loc[metrics_df["silhouette"].idxmax()]
    best_k = int(best_row["k"])
    best_labels, best_centroids = results_by_k[best_k]

    print(
        f"\nSelected k = {best_k} "
        f"(silhouette = {best_row['silhouette']:.4f}, inertia = {best_row['inertia']:.2f})"
    )

    # 6. Supporting visualisations
    fig_sil = plot_silhouette_scores(
        metrics_df["k"].tolist(),
        metrics_df["silhouette"].tolist(),
        best_k=best_k,
    )
    fig_sil.savefig(os.path.join(OUTPUT_DIR, "silhouette_scores.png"), dpi=150)
    plt.close(fig_sil)

    # 2D cluster plot using cluster_maker for the chosen k
    fig_best, _ = plot_clusters_2d(
        X_scaled,
        best_labels,
        centroids=best_centroids,
        title=f"Simulated Data Clusters (k = {best_k})",
    )
    fig_best.savefig(os.path.join(OUTPUT_DIR, f"clusters_2d_k{best_k}.png"), dpi=150)
    plt.close(fig_best)

    # Neighbouring k plots (k-1 and k+1) for visual comparison
    for alt_k in (best_k - 1, best_k + 1):
        if alt_k in results_by_k:
            alt_labels, alt_centroids = results_by_k[alt_k]
            fig_alt, _ = plot_clusters_2d(
                X_scaled,
                alt_labels,
                centroids=alt_centroids,
                title=f"Comparison: Simulated Data Clusters (k = {alt_k})",
            )
            fig_alt.savefig(
                os.path.join(OUTPUT_DIR, f"clusters_2d_k{alt_k}.png"), dpi=150
            )
            plt.close(fig_alt)

    # Pairwise projections across all features
    fig_pair = plot_pairwise_clusters(X_scaled, best_labels, numeric_cols, best_k)
    fig_pair.savefig(os.path.join(OUTPUT_DIR, f"pairwise_clusters_k{best_k}.png"), dpi=150)
    plt.close(fig_pair)

    # Cluster size balance
    fig_sizes = plot_cluster_sizes(best_labels, best_k)
    fig_sizes.savefig(os.path.join(OUTPUT_DIR, f"cluster_sizes_k{best_k}.png"), dpi=150)
    plt.close(fig_sizes)

    # 7. Export final labelled dataset
    df_out = df.copy()
    df_out["cluster"] = best_labels
    export_to_csv(
        df_out,
        os.path.join(OUTPUT_DIR, f"simulated_data_clustered_k{best_k}.csv"),
        include_index=False,
    )

    print(f"\nAnalysis complete. All outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()