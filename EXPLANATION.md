# Explanation - Task 2

## What was wrong with `demo/cluster_plot.py`

The script ran without crashing, but it had two mistakes.

**1. k was capped at 3.** The call to `run_clustering` used `k = min(k, 3)`, so the
runs for k = 4 and k = 5 were actually done with k = 3. This showed up in the output:
k = 3, 4 and 5 all gave exactly the same inertia (43.27) and silhouette (0.725), even
though inertia should keep going down as k goes up. The files were still named `_k4`
and `_k5`, which made it misleading. I changed it to `k=k`.

**2. The silhouette plot was never made.** At the end the script checks
`if "silhouette_score" in metrics_df.columns`, but `run_clustering` stores the score
under the key `"silhouette"`. So the condition was always false and the bar chart was
silently skipped. I changed both uses of `"silhouette_score"` to `"silhouette"`.

After the fixes each k gives a different result, and `demo_data_silhouette.png` is
created:

| k | inertia | silhouette |
|---|---------|------------|
| 2 | 185.32  | 0.606      |
| 3 | 43.27   | 0.725      |
| 4 | 26.09   | 0.672      |
| 5 | 21.30   | 0.611      |

Inertia now decreases with k as expected, and the silhouette score peaks at k = 3,
which suggests the data has three clusters.

(To run the script at all I first had to install the package with `pip install -e .`,
otherwise `from cluster_maker import run_clustering` fails with `ModuleNotFoundError`
when the script is run from the project root.)

## What the corrected script does

Run with `python demo/cluster_plot.py data/demo_data.csv`:

1. Checks a CSV path was given and the file exists.
2. Reads the CSV and takes the first two numeric columns as features.
3. For k = 2, 3, 4 and 5 it calls `run_clustering` (manual k-means, standardised
   features, `random_state=42`), then:
   - saves the data with a `cluster` column to `demo_output/<name>_clustered_k<k>.csv`
   - saves the 2D cluster plot to `demo_output/<name>_k<k>.png`
   - prints the inertia and silhouette score.
4. Saves all the metrics in one table, `demo_output/<name>_metrics.csv`.
5. Plots a bar chart of silhouette score against k, `demo_output/<name>_silhouette.png`,
   so the different values of k can be compared.

## Overview of the `cluster_maker` package

`cluster_maker` is a small package for making clustered data, clustering it with
k-means, checking how good the clustering is, and plotting the results.

- **`dataframe_builder.py`** - creates synthetic data. `define_dataframe_structure`
  sets up the cluster centres, and `simulate_data` generates Gaussian points around
  them, with a `true_cluster` column.
- **`data_analyser.py`** - basic summaries of a DataFrame (`describe()` statistics and
  the correlation matrix).
- **`data_exporter.py`** - writes DataFrames out, either as CSV or as a plain-text table.
- **`preprocessing.py`** - gets data ready for clustering. `select_features` picks the
  feature columns and checks they exist and are numeric, and `standardise_features`
  scales them to mean 0 and variance 1 so no feature dominates the distances.
- **`algorithms.py`** - the clustering itself: a hand-written k-means (`init_centroids`,
  `assign_clusters`, `update_centroids`, `kmeans`) and a wrapper around scikit-learn's
  `KMeans` (`sklearn_kmeans`).
- **`evaluation.py`** - measures the quality of a clustering: inertia, silhouette score
  and an elbow curve (inertia over a range of k).
- **`plotting_clustered.py`** - matplotlib plots: a 2D scatter of the clusters with
  centroids marked, and the elbow plot.
- **`interface.py`** - `run_clustering` ties it all together. It loads a CSV, selects
  and standardises the features, runs the chosen algorithm, works out the metrics,
  makes the plots, can save the labelled data, and returns everything in a dictionary.
  This is the main entry point most users need.
