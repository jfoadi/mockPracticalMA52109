import os
import matplotlib.pyplot as plt
from cluster_maker.interface import run_clustering

# Define paths
DATA_PATH = "data/simulated_data.csv"
OUTPUT_DIR = "demo_output"
FEATURE_COLS = ["feature_1", "feature_2", "feature_3", "feature_4"]

def main():
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("--- Step 1: Using the Elbow Method to find the best k ---")
    # We run the clustering for k=2 to k=6 and compute the elbow curve.
    # We use the sklearn_kmeans algorithm here for robustness.
    elbow_results = run_clustering(
        input_path=DATA_PATH,
        feature_cols=FEATURE_COLS,
        algorithm="sklearn_kmeans",
        k=2, # Arbitrary starting k
        standardise=True,
        compute_elbow=True,
        elbow_k_values=[2, 3, 4, 5, 6],
        random_state=42
    )
    
    # Save the elbow plot
    elbow_plot_path = os.path.join(OUTPUT_DIR, "elbow_curve.png")
    elbow_results["fig_elbow"].savefig(elbow_plot_path, dpi=150)
    plt.close(elbow_results["fig_elbow"])
    print(f"Elbow curve saved to {elbow_plot_path}")
    
    # Print the inertias to justify the choice
    print("\nInertias for different k values:")
    for k, inertia in elbow_results["elbow_inertias"].items():
        print(f"k={k}: Inertia={inertia:.2f}")

    # Based on the data distribution, we choose k=4 for the final analysis.
    BEST_K = 4
    print(f"\n--- Step 2: Final Clustering with optimal k={BEST_K} ---")
    
    final_results = run_clustering(
        input_path=DATA_PATH,
        feature_cols=FEATURE_COLS,
        algorithm="sklearn_kmeans",
        k=BEST_K,
        standardise=True,
        output_path=os.path.join(OUTPUT_DIR, "simulated_data_clustered.csv"),
        random_state=42
    )
    
    # Save the cluster plot
    cluster_plot_path = os.path.join(OUTPUT_DIR, "final_clusters.png")
    final_results["fig_cluster"].savefig(cluster_plot_path, dpi=150)
    plt.close(final_results["fig_cluster"])
    print(f"Final cluster plot saved to {cluster_plot_path}")
    
    # Print the final metrics to justify the separation
    print("\nFinal Metrics:")
    print(f"Silhouette Score: {final_results['metrics']['silhouette']:.4f}")
    print("(A score closer to 1.0 indicates well-separated, dense clusters.)")
    print("\nAnalysis complete. Check the 'demo_output' folder for plots and the clustered CSV.")

if __name__ == "__main__":
    main()