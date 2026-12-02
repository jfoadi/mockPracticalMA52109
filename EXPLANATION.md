### Explanation of what was wrong with the cluster
The original `demo/cluster_plot.py` ran without raising errors, but contained two logical bugs:

1. **Cluster count capped at 3 (`k = min(k, 3)`):** Although the script looped over `k in (2, 3, 4, 5)`, it passed `k = min(k, 3)` to `run_clustering()`. As a result, the runs for `k = 4` and `k = 5` actually performed clustering with `k = 3`, producing identical cluster plots, labelled CSVs, and evaluation metrics for `k = 3, 4, 5`.
   - **Fix:** Replaced `k = min(k, 3)` with `k=k`.

2. **Mismatched silhouette metric key (`"silhouette_score"` vs `"silhouette"`):** The script checked `if "silhouette_score" in metrics_df.columns:` before plotting the silhouette bar chart. However, `run_clustering()` returns the metric under the key `"silhouette"`. Because the check evaluated to `False`, the silhouette comparison plot was silently skipped.
   - **Fix:** Updated the column lookup and plotting call to use `"silhouette"`.

## What the Corrected Demo Script Does

When invoked with `python demo/cluster_plot.py data/demo_data.csv`, the corrected script:

- Validates the command-line argument and reads the input CSV, selecting the first two numeric columns as features.
- Runs k-means clustering via `cluster_maker.run_clustering` for each `k` in `{2, 3, 4, 5}` with feature standardisation enabled and `random_state=42`.
- Saves, for each `k`, a labelled dataset (`demo_data_clustered_k{k}.csv`) and a 2D cluster scatter plot with centroids (`demo_data_k{k}.png`) in `demo_output/`.
- Aggregates inertia and silhouette scores across all `k` values into `demo_output/demo_data_metrics.csv`.
- Generates and saves a bar chart comparing silhouette scores across `k` (`demo_output/demo_data_silhouette.png`).