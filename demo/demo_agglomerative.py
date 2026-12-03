from __future__ import annotations

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cluster_maker.preprocessing import select_features, standardise_features
from cluster_maker.algorithms import sklearn_kmeans
from cluster_maker.agglomerative import agglomerative_clustering
from cluster_maker.evaluation import silhouette_score_sklearn
from cluster_maker.plotting_clustered import plot_clusters_2d
from cluster_maker.data_exporter import export_to_csv

DATA_PATH = os.path.join("data", "difficult_dataset.csv")
OUTPUT_DIR = os.path.join("demo_output", "agglomerative")
CANDIDATE_K = (2, 3, 4, 5)
RANDOM_STATE = 42


def main() -> None:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    numeric_cols = [
        col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])
    ]
    if len(numeric_cols) < 2:
        raise ValueError("Dataset must contain at least two numeric columns.")

    X_df = select_features(df, numeric_cols)
    X_scaled = standardise_features(X_df.to_numpy(dtype=float))

    # Transform 2D concentric rings into 1D radial distance from the centre
    radii = np.linalg.norm(X_scaled - X_scaled.mean(axis=0), axis=1)
    X_radial = radii.reshape(-1, 1)

    rows = []
    radial_results = {}
    kmeans_results = {}

    print("=== Radial Agglomerative Clustering (Ward) vs 2D K-Means ===")
    for k in CANDIDATE_K:
        # Agglomerative clustering on radial feature
        lbl_rad, _ = agglomerative_clustering(X_radial, k=k, linkage="ward")
        sil_rad = silhouette_score_sklearn(X_radial, lbl_rad)
        radial_results[k] = lbl_rad
        rows.append(
            {
                "algorithm": "agglomerative_radial_ward",
                "k": k,
                "silhouette_radial": sil_rad,
            }
        )

        # Baseline: standard 2D K-Means
        lbl_km, _ = sklearn_kmeans(X_scaled, k=k, random_state=RANDOM_STATE)
        sil_km_rad = silhouette_score_sklearn(X_radial, lbl_km)
        kmeans_results[k] = lbl_km
        rows.append(
            {
                "algorithm": "sklearn_kmeans_2d",
                "k": k,
                "silhouette_radial": sil_km_rad,
            }
        )

        print(
            f"k={k} | radial agglomerative silhouette={sil_rad:.4f} | "
            f"2D kmeans radial silhouette={sil_km_rad:.4f}"
        )

    metrics_df = pd.DataFrame(rows)
    export_to_csv(
        metrics_df,
        os.path.join(OUTPUT_DIR, "difficult_radial_agglomerative_metrics.csv"),
        include_index=False,
    )

    # Select optimal k by highest radial silhouette score
    agg_df = metrics_df[metrics_df["algorithm"] == "agglomerative_radial_ward"]
    best_row = agg_df.loc[agg_df["silhouette_radial"].idxmax()]
    best_k = int(best_row["k"])
    best_labels = radial_results[best_k]

    print(
        f"\nSelected radial agglomerative clustering: k={best_k} "
        f"(radial silhouette={best_row['silhouette_radial']:.4f})"
    )
    print("\nPer-cluster radial summary:")
    for cluster_id in np.unique(best_labels):
        r_c = radii[best_labels == cluster_id]
        print(
            f"  Cluster {cluster_id}: n={len(r_c):3d}, "
            f"mean={r_c.mean():.3f}, std={r_c.std():.3f}, "
            f"range=[{r_c.min():.3f}, {r_c.max():.3f}]"
        )

    # 1. 2D cluster plot using cluster_maker (labels from radial agglomerative)
    fig_best, _ = plot_clusters_2d(
        X_scaled,
        best_labels,
        centroids=None,
        title=f"Radial Agglomerative Clustering (k = {best_k})",
    )
    fig_best.savefig(
        os.path.join(OUTPUT_DIR, f"radial_agglomerative_k{best_k}.png"),
        dpi=150,
    )
    plt.close(fig_best)

    # 2. Side-by-side comparison: 2D K-Means vs Radial Agglomerative
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    panels = [
        (f"2D K-Means (k = {best_k})", kmeans_results[best_k]),
        (f"Radial Agglomerative (k = {best_k})", best_labels),
    ]
    for ax, (title, lbls) in zip(axes, panels):
        ax.scatter(
            X_scaled[:, 0], X_scaled[:, 1], c=lbls, cmap="tab10", s=20, alpha=0.85
        )
        ax.set_title(title)
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.set_aspect("equal", adjustable="box")

    fig.suptitle(f"difficult_dataset.csv Comparison (k = {best_k})", y=1.02)
    fig.tight_layout()
    fig.savefig(
        os.path.join(OUTPUT_DIR, f"comparison_kmeans_vs_radial_agglomerative_k{best_k}.png"),
        dpi=150,
    )
    plt.close(fig)

    # 3. Radial distribution histogram coloured by cluster
    fig_rad, ax_rad = plt.subplots(figsize=(7, 4.5))
    for cluster_id in np.unique(best_labels):
        ax_rad.hist(
            radii[best_labels == cluster_id],
            bins=20,
            alpha=0.65,
            edgecolor="black",
            label=f"Cluster {cluster_id}",
        )
    ax_rad.set_xlabel("Radius from centre (standardised)")
    ax_rad.set_ylabel("Sample count")
    ax_rad.set_title(f"Radial Distribution by Cluster (k = {best_k})")
    ax_rad.legend()
    ax_rad.grid(axis="y", alpha=0.4)
    fig_rad.tight_layout()
    fig_rad.savefig(
        os.path.join(OUTPUT_DIR, f"radial_distribution_k{best_k}.png"),
        dpi=150,
    )
    plt.close(fig_rad)

    # 4. Export labelled dataset
    df_out = df.copy()
    df_out["radius"] = radii
    df_out["cluster"] = best_labels
    export_to_csv(
        df_out,
        os.path.join(OUTPUT_DIR, f"difficult_clustered_radial_k{best_k}.csv"),
        include_index=False,
    )

    print(f"\nDemo complete. Outputs saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()