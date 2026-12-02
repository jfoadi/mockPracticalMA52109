## What was wrong with the demo script

The original demo passed `min(k, 3)` to `run_clustering`, limiting each run to
at most three clusters. I removed this cap so the requested value of `k` is
passed through unchanged. The demo also looked for a `silhouette_score`
metric, but `run_clustering` returns the metric under the key `silhouette`.
I updated the demo to use the correct key.

## What cluster_plot.py does

The script accepts an optional CSV path and uses `data/demo_data.csv` by
default. It selects the first two numeric columns as features and standardises
them before clustering. It runs the package's K-means algorithm with 2, 3, 4,
and 5 clusters, using a fixed random seed so the results are repeatable. For
each value of `k`, it saves a CSV containing the cluster labels and a plot of
the clustered points. It also prints the inertia and silhouette metrics and
saves a CSV summarising them. Finally, it creates a bar chart comparing the
silhouette scores for the four cluster counts. All outputs are saved in the
`demo_output` directory.

## What the package does

`cluster_maker` provides tools for preparing data and exploring clustering.
`preprocessing.py` selects and standardises features. `algorithms.py`
implements manual and scikit-learn K-means algorithms. `evaluation.py`
contains functions for calculating metrics such as inertia and silhouette
score. `plotting_clustered.py` provides functions for visualising clusters
and elbow curves. The high-level `run_clustering` interface brings these
components together, alongside utilities for generating, analysing, and
exporting data.