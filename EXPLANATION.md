# Statement of integrity

I confirm that this submission is my own work, completed during the mock
practical session, and that I understand all of the code and documentation
I have submitted.

## Use of generative AI

This was an Open Lane assessment. I used Claude (Anthropic) as a GenAI tool:

- **Task 1:** to help interpret test failures and tracebacks; I located and
  fixed the bugs in `algorithms.py` myself.
- **Task 2:** to check my reasoning about the demo script's errors and to help
  draft the package overview in `EXPLANATION.md`, which I edited.
- **Task 3:** to discuss suitable test ideas and assertion methods; I wrote
  and adapted the tests and their comments.
- **Task 4:** to help plan the analysis and draft `simulated_clustering.py`;
  I reviewed every line, fixed errors, adapted it to the package, and checked
  the outputs.
- **Task 5:** to help design `agglomerative.py` and draft the demo; after
  testing, I changed the approach (ward linkage on distance from centre) when
  the first version produced incorrect clusters.

All AI suggestions were critically evaluated, tested and modified where
necessary before inclusion.

## What was wrong with the script:

1) Only two of the 4 cluster plots we're correctly plotted. demo_data_k4.png and 
demo_data_k5.png were the same as demo_data_k3 - meaning k=3 was being used for
these two cases. The fix was line 62: k = min(k,3) -> k = k.

2) The silhouette score plot wasn't appearing in the output. The file,
interface.py contains the function, run_clustering, used for this demo. This 
function set the metric sil to "silhouette" in the dictionary metric. The fix was
to set "silhouette_score" in demo to "silhouette" instead.

## After the fixes:

The demo script now takes a data file (CSV) of points, computes the centroids 
based on the data, then plots a scatter plot of the data and their respective 
centroids. This is done for k = 2,...,5, k being the number of centroids/
clusters. It also calculates the silhouette and inertia for each k, producing a
bar graph of the silhouette for each k, making it clear to see the best k based
on silhouette. 

## Overview of the cluster_maker package:

"cluster_maker" is a Python package used for generating, clustering, evaluating
and visualising data with k-means.

## Included modules:
- **algorithms.py**: a manual k-means ("init_centroids", "assign_clusters", "update_centroids", "kmeans") and a scikit-learn wrapper ("sklearn_kmeans").
- **data_analyser.py**: descriptive statistics and correlation matrices for a DataFrame.
- **data_exporter.py**: saves DataFrames to CSV or as a formatted text table.
- **dataframe_builder**: defines cluster centres ("define_dataframe_structure") and simulates Gaussian-noise data around them ("simulate_data"), including a "true_cluster" column for checking results.
- **evaluation.py**: clustering quality measures: inertia, silhouette score, and inertia across several k (elbow method).
- **interface.py**: "run_clustering", which runs the full pipeline (load -> select -> standardise -> cluster -> evaluate -> plot -> optionally export) in one call.
- **plotting_clustered.py**: 2D cluster scatter plots with centroids, and elbow plots.
- **preprocessing.py**: selects numeric feature columns ("select_features") and standardises them to mean 0, standard deviation 1 ("standardise_features") so that every feature contributes equally to distances.
