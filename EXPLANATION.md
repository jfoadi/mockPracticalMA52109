# Task 2: Demo script explanation

## What was wrong and what changed

The demo loop was intended to compare K-means results for `k = 2, 3, 4, 5`, but it passed `min(k, 3)` to `run_clustering`. That meant the run labelled `k = 5` actually used three clusters. The script now passes the current loop value directly, so the labels, saved CSV files, and clustering plots match the requested cluster count.

The script also checked for a metric named `silhouette_score`, while `run_clustering` returns the metric under the key `silhouette`. As a result, the silhouette comparison plot was never produced. The script now uses the correct key and saves the comparison plot.

Finally, this environment selected Matplotlib's macOS GUI backend, which aborted when the script tried to create a figure in a non-interactive run. The script now selects the `Agg` backend before importing `pyplot`, so it can create and save figures without opening a GUI window.

## What the corrected demo does

Run it from the project root with:

```bash
python demo/cluster_plot.py data/demo_data.csv
```

It reads the CSV, selects its first two numeric columns, and runs the package's K-means workflow for `k = 2, 3, 4, 5`. For each value it saves a labelled CSV and a cluster plot under `demo_output/`, and prints inertia and silhouette metrics. It also saves a bar chart comparing silhouette scores across the four values of `k`. In the checked run, `k = 3` had the highest silhouette score among the values compared.

## Overview of `cluster_maker`

- `preprocessing.py` selects requested numeric feature columns and standardises feature arrays.
- `algorithms.py` contains the manual K-means implementation, its scikit-learn wrapper, and centroid assignment/update helpers.
- `evaluation.py` calculates inertia and silhouette scores and builds inertia values for elbow analysis.
- `plotting_clustered.py` provides 2D cluster and elbow plots.
- `interface.py` connects loading, preprocessing, clustering, evaluation, plotting, and optional CSV export in `run_clustering`.
- `data_analyser.py` provides descriptive statistics and correlations; `dataframe_builder.py` creates synthetic clustered data; `data_exporter.py` writes DataFrames to CSV.
