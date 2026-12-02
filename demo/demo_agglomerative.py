from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker import (
    agglomerative_clustering,
    plot_clusters_2d,
    select_features,
    silhouette_score_sklearn,
    standardise_features,
)


DATA_PATH = PROJECT_ROOT / "data" / "difficult_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "demo_output" / "agglomerative"
LINKAGES = ("ward", "complete", "average", "single")
CLUSTER_COUNTS = range(2, 9)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA_PATH)
    feature_cols = data.select_dtypes(include="number").columns.tolist()
    if len(feature_cols) < 2:
        raise ValueError("The dataset must contain at least two numeric features to plot.")

    features = select_features(data, feature_cols).to_numpy(dtype=float)
    scaled = standardise_features(features)
    candidates = []
    fitted = {}

    for linkage in LINKAGES:
        for k in CLUSTER_COUNTS:
            result = agglomerative_clustering(scaled, n_clusters=k, linkage=linkage)
            labels = np.asarray(result[0]).reshape(-1)
            centroids = np.asarray(result[1])
            if np.unique(labels).size < 2:
                continue
            score = silhouette_score_sklearn(scaled, labels)
            candidates.append({"linkage": linkage, "k": k, "silhouette": score})
            fitted[(linkage, k)] = (labels, centroids)

    if not candidates:
        raise RuntimeError("No candidate clustering produced at least two clusters.")
    comparison = pd.DataFrame(candidates).sort_values("silhouette", ascending=False)
    best = comparison.iloc[0]
    best_linkage = str(best["linkage"])
    best_k = int(best["k"])
    labels, centroids = fitted[(best_linkage, best_k)]

    print("Best hierarchical clustering candidates (silhouette score):")
    print(comparison.head(8).to_string(index=False, formatters={"silhouette": "{:.3f}".format}))
    print(
        f"\nSelected linkage={best_linkage}, k={best_k}; "
        f"silhouette={best['silhouette']:.3f}."
    )

    labelled = data.copy()
    labelled["cluster"] = labels
    labelled.to_csv(OUTPUT_DIR / "difficult_dataset_clustered.csv", index=False)
    comparison.to_csv(OUTPUT_DIR / "linkage_comparison.csv", index=False)

    cluster_fig, _ = plot_clusters_2d(
        scaled,
        labels,
        centroids=centroids,
        title=f"Agglomerative clustering: {best_linkage}, k={best_k}",
    )
    cluster_fig.savefig(OUTPUT_DIR / "selected_clusters.png", dpi=160)
    plt.close(cluster_fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for linkage in LINKAGES:
        subset = comparison[comparison["linkage"] == linkage].sort_values("k")
        ax.plot(subset["k"], subset["silhouette"], marker="o", label=linkage)
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score")
    ax.set_title("Agglomerative linkage and cluster-count comparison")
    ax.set_xticks(list(CLUSTER_COUNTS))
    ax.grid(True, alpha=0.3)
    ax.legend(title="Linkage")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "silhouette_comparison.png", dpi=160)
    plt.close(fig)
    print(f"Cluster labels, comparison table, and plots saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
