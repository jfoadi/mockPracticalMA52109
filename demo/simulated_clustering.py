from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from cluster_maker import plot_elbow, run_clustering


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "simulated_data.csv"
OUTPUT_DIR = PROJECT_ROOT / "demo_output" / "simulated_clustering"
K_VALUES = list(range(2, 8))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA_PATH)
    feature_cols = data.select_dtypes(include="number").columns.tolist()

    if len(feature_cols) < 2:
        raise ValueError("The simulated dataset must contain at least two numeric features.")

    results = {}
    rows = []
    for k in K_VALUES:
        result = run_clustering(
            input_path=str(DATA_PATH),
            feature_cols=feature_cols,
            algorithm="sklearn_kmeans",
            k=k,
            standardise=True,
            random_state=42,
        )
        results[k] = result
        rows.append({"k": k, **result["metrics"]})

    scores = pd.DataFrame(rows)
    best_k = int(scores.loc[scores["silhouette"].idxmax(), "k"])
    best_result = results[best_k]

    print("Cluster-count comparison (features standardised before clustering):")
    print(scores.to_string(index=False, formatters={
        "inertia": "{:.2f}".format,
        "silhouette": "{:.3f}".format,
    }))
    print(
        f"\nSelected k={best_k}: it has the highest silhouette score "
        f"({best_result['metrics']['silhouette']:.3f}) among the tested values."
    )
    print("Use the elbow plot as a second check: inertia should fall as k grows, with diminishing gains.")

    scores.to_csv(OUTPUT_DIR / "cluster_metrics.csv", index=False)
    labelled = data.copy()
    labelled["cluster"] = best_result["labels"]
    labelled.to_csv(OUTPUT_DIR / "simulated_data_clustered.csv", index=False)

    best_result["fig_cluster"].suptitle(f"Selected clustering (k={best_k})", y=1.02)
    best_result["fig_cluster"].savefig(OUTPUT_DIR / "selected_clusters.png", dpi=160, bbox_inches="tight")
    plt.close(best_result["fig_cluster"])

    elbow_fig, _ = plot_elbow(
        scores["k"].tolist(),
        scores["inertia"].tolist(),
        title="Elbow check for simulated data",
    )
    elbow_fig.savefig(OUTPUT_DIR / "elbow.png", dpi=160)
    plt.close(elbow_fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(scores["k"], scores["silhouette"], color="steelblue")
    ax.axvline(best_k, color="darkorange", linestyle="--", label=f"Selected k={best_k}")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score")
    ax.set_title("Cluster separation across candidate k values")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "silhouette_scores.png", dpi=160)
    plt.close(fig)

    print(f"Plots, metrics, and labelled data saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
