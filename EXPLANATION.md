## What was wrong with the demo script

The demo had the line "k = min(k, 3)" in the inputs of run_clustering, which makes it call the clustering function with an input of at most 3 clusters. To fix this, I have changed the line to "k = k". Additionally, run_clustering returns a "silhouette" column, while the demo had a line looking for a "silhouette_score" column, which doesn't exist. I have changed the demo to fix that.

## What cluster_plot.py does

The script takes a CSV file path as its command-line argument, selects the first two numeric columns as features, and standardises them before clustering. It runs the package's K-means algorithm separately with 2, 3, 4, and 5 clusters, using a fixed random seed so results are repeatable. For each value of k, it saves a CSV with the cluster labels and a plot of the clustered points. It also prints the inertia and silhouette metrics, and saves a CSV summarising those metrics. It also creates a bar chart comparing silhouette scores across the four cluster counts. The outputs are written to the `demo_output` directory.

## What the package does

`cluster_maker` provides tools for preparing data and exploring clustering. `preprocessing.py` select and standardise features in the data. `algorithms.py` implements manual and scikit-learn K-means algorithms. `evaluation.py` contains functions calculate metrics such as inertia and silhouette score. `plotting_clustered.py` has functions to visualise clusters and elbow curves. The high-level `run_clustering` interface brings these together, with additional utilities for generating, analysing, and exporting data.