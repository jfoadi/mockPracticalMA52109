###
# cluster_analysis.py
#
# Analyse simulated_data.csv using cluster_maker and determine
# a plausible clustering structure.
#
# Manav Chauhan - University of Bath
# 02-12-2026.
#
###
###

import os

import matplotlib.pyplot as plt
import pandas as pd
from cluster_maker import run_clustering

DATA_PATH = "data/simulated_data.csv"
OUTPUT_DIR = "my_output"

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    feature_cols = list(df.columns)

    metrics = []

    candidate_results = {}

    for k in range(2, 8):

        result = run_clustering(
            input_path=DATA_PATH,
            feature_cols=feature_cols,
            algorithm="kmeans",
            k=k,
            standardise=True,
            random_state=42,
            compute_elbow=False,
        )

        inertia = result["metrics"]["inertia"]
        silhouette = result["metrics"]["silhouette"]

        metrics.append(
            {
                "k": k,
                "inertia": inertia,
                "silhouette": silhouette,
            }
        )

        candidate_results[k] = result

        fig = result["fig_cluster"]
        fig.savefig(
            os.path.join(
                OUTPUT_DIR,
                f"cluster_plot_k{k}.png"
            ),
            dpi=150,
        )
        plt.close(fig)

    metrics_df = pd.DataFrame(metrics)

    metrics_df.to_csv(
        os.path.join(OUTPUT_DIR, "clustering_metrics.csv"),
        index=False,
    )

    
    # Silhouette comparison
    
    plt.figure(figsize=(6, 4))

    plt.plot(
        metrics_df["k"],
        metrics_df["silhouette"],
        marker="o",
    )

    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Silhouette score")
    plt.title("Silhouette score by cluster count")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "silhouette_comparison.png",
        ),
        dpi=150,
    )

    plt.close()

    
    # Inertia comparison

    plt.figure(figsize=(6, 4))

    plt.plot(
        metrics_df["k"],
        metrics_df["inertia"],
        marker="o",
    )

    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Inertia")
    plt.title("Inertia by cluster count")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "inertia_comparison.png",
        ),
        dpi=150,
    )

    plt.close()

    
    # Elbow method
    
    elbow_result = run_clustering(
        input_path=DATA_PATH,
        feature_cols=feature_cols,
        algorithm="kmeans",
        k=3,
        standardise=True,
        random_state=42,
        compute_elbow=True,
        elbow_k_values=list(range(1, 11)),
    )

    elbow_result["fig_elbow"].savefig(
        os.path.join(
            OUTPUT_DIR,
            "elbow_curve.png",
        ),
        dpi=150,
    )

    plt.close(elbow_result["fig_elbow"])


    # Recommended number of clusters
    best_k = metrics_df.sort_values(
        by="silhouette",
        ascending=False,
    )["k"].iloc[0]

    print("\nRecommended clustering:")
    print(f"k = {best_k}")

    print("\nMetrics summary:")
    print(metrics_df)


if __name__ == "__main__":
    main()


""""
My conclusion
Visual inspection of the dataset suggests the
presence of approximately six distinct groups.
This observation was then investigated quantitatively
using inertia, silhouette scores, and the elbow method.
The results supported a clustering solution near k=6,
providing evidence that the visually apparent structure
corresponds to meaningful clusters.
"""