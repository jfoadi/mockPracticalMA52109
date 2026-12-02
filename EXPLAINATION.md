Overview
--------
This script demonstrates k-means clustering on 2D data and compares the
results for k = 2, 3, 4 and 5, to help choose the number of clusters.

How it works
------------
1. Input checks
   - Takes one command-line argument: the path to a CSV file.
   - Exits with an error if the argument is missing or the file does not exist.
   - Creates the output folder "demo_output" if it does not exist.

2. Feature selection
   - Reads the CSV with pandas and keeps only the numeric columns.
   - Requires at least two numeric columns.
   - Uses the first two numeric columns as features, so the data can be
     plotted in 2D.

3. Clustering loop (k = 2, 3, 4, 5)
   For each k, it calls run_clustering() from the cluster_maker package, which:
   - standardises the features (mean 0, standard deviation 1) so neither
     column dominates the distance calculation
   - runs k-means with a fixed random seed (42) so results are reproducible
   - saves the data with cluster labels to <name>_clustered_k<k>.csv
   - returns a scatter plot coloured by cluster and a set of quality metrics
   The script saves each plot as <name>_k<k>.png and prints the metrics.

4. Summary
   - Combines the metrics from all runs into one table: <name>_metrics.csv
   - If a silhouette score is available, saves a bar chart of silhouette
     score against k: <name>_silhouette.png
   - The silhouette score ranges from -1 to 1. Higher values mean points
     fit their own cluster well and are well separated from other clusters.

Purpose
-------
Comparing the cluster plots and silhouette scores across k shows which number
of clusters best fits the data. The script uses the silhouette score instead
of the elbow method (inertia vs. k).

Bug fixed
---------
The call to run_clustering() originally passed k = min(k, 3). That capped
k at 3, so the runs labelled k = 4 and k = 5 actually used 3 clusters and
repeated the k = 3 result. Passing k=k makes each run use the k it is
labelled with.