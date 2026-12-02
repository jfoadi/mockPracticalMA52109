# Task 2: Cluster plot demo

## What was wrong and how it was fixed

The demo loops over cluster counts 2, 3, 4, and 5, but passed `min(k, 3)` to `run_clustering`. As a result, the runs labelled k=4 and k=5 actually used three clusters. The call now passes the current loop value directly, so every run uses the requested number of clusters.

The metrics returned by `run_clustering` call the score `silhouette`, while the demo looked for a column called `silhouette_score`. That condition prevented the silhouette summary chart from being created. The demo now checks and plots the `silhouette` column.

## What the corrected demo does

Run it from the project root with:

```bash
python demo/cluster_plot.py data/demo_data.csv
```

The script reads the CSV, selects its first two numeric columns as the features, and runs manual k-means for k=2, 3, 4, and 5. It standardises those features, uses a fixed random seed for reproducibility, and reports inertia and silhouette metrics. It saves a labelled CSV and a cluster plot for each k in `demo_output/`, along with a CSV summary of the metrics and a silhouette comparison chart.

## Overview of `cluster_maker`

`cluster_maker` provides a small clustering workflow built from reusable components:

- **Preprocessing** (`preprocessing.py`) selects numeric feature columns and standardises them.
- **Algorithms** (`algorithms.py`) provides a manual k-means implementation, a scikit-learn k-means wrapper, centroid initialisation, cluster assignment, and centroid updates.
- **Evaluation** (`evaluation.py`) computes inertia and silhouette scores and supports inertia comparisons across cluster counts.
- **Plotting** (`plotting_clustered.py`) creates two-dimensional cluster plots and elbow plots.
- **Interface** (`interface.py`) ties together loading, preprocessing, clustering, evaluation, plotting, and optional CSV export through `run_clustering`.
- **Data utilities** build simulated clustered data, calculate descriptive statistics and correlations, and export data (`dataframe_builder.py`, `data_analyser.py`, and `data_exporter.py`).
