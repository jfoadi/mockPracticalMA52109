## Script Review

### Intended Behaviour

The script is intended to run **k-means clustering** for:

- k = 2
- k = 3
- k = 4
- k = 5

and generate clustered datasets, cluster plots, and evaluation metrics for comparison.


The script should:

1. Load the input CSV file.
2. Select the first two numeric columns as clustering features.
3. Standardise the data.
4. Run k-means clustering.
5. Export the clustered dataset.
6. Generate a cluster visualisation.
7. Record metrics (inertia and silhouette score).
8. Produce summary plots comparing clustering performance for different cluster values.


<br /><br />

### What the Script Was Actually Doing

Two issues prevented correct functionality:

1. **Cluster count was limited to 3**

```python
k=min(k, 3)
```

This caused requests for 4 or 5 clusters to actually run with only 3 clusters.

2. **Silhouette plot was never generated**

```python
if "silhouette_score" in metrics_df.columns:
```

The metric returned by `run_clustering()` is named `"silhouette"`, so this condition was never met.

<br /><br />

### Fixes

1. #### Replaced:

```python
k=min(k, 3)
```
with:
```python
k=k
```

<br />

2. #### Corrected:

```python
"silhouette_score"
```
to:
```python
"silhouette"
```

So silhouette score visualisations are now produced.

<br />

3. #### Fixed and Added Visualisations.

Added inertia visualisation and integer x-axis ticks to improve output readability.

### Outcome

The script now performs clustering exactly as documented, correctly visualises all available evaluation metrics, and produces outputs that accurately reflect the requested number of clusters.





## Overview of the `cluster_maker` Package

`cluster_maker` is a package for performing **k-means cluster analysis**, evaluating clustering, and visualising results. It provides a complete workflow from data preparation through to cluster interpretation and export.

The package is organised into several components, each responsible for a specific stage of the clustering process.

### preprocessing.py

The preprocessing module prepares data before clustering by:

- Selecting user-specified feature columns.
- Validating that selected features are numeric.
- Standardising features using z-score scaling.

This ensures all variables are on a comparable scale before distance-based clustering is performed.
The following data wrangling files have self exaplanatory and simple functionality so they have not been discussed in depth:
[data_analyser](cluster_maker/data_analyser.py),
[data_exporter](cluster_maker/data_exporter.py) &
[dataframe_builder](cluster_maker/dataframe_builder.py)

The substantial functionality is handled by the following files:

### [algorithms](cluster_maker/algorithms.py)

(Fixed in answer 1)
The algorithms module contains the clustering implementations.

It provides:

- A custom implementation of the **k-means algorithm**, including centroid initialisation, cluster assignment, and centroid updating.
- A wrapper for **scikit-learn's KMeans** implementation for comparison and validation.

These functions generate cluster labels and centroid locations from the input data.

### [evaluation](cluster_maker/evaluation.py)

Measures clustering performance using commonly used metrics.

It includes:

- **Inertia**, which measures within-cluster variation.
- **Silhouette score**, which measures cluster separation and cohesion.
- **Elbow curve generation**, which evaluates inertia across multiple values of *k* to support cluster selection.

These metrics help assess how well the data has been partitioned.

### [plotting_clustered](cluster_maker/plotting_clustered.py)

Provides visual representations of clustering results.

It can generate:

- 2D scatter plots showing clustered observations.
- Centroid overlays for cluster interpretation.
- Elbow curves for comparing clustering performance across different values of *k*.

These visualisations make clustering behaviour easier to interpret and communicate.

### [interface](cluster_maker/interface.py)

Provides a high-level interface (`run_clustering()`), which coordinates the complete workflow:

1. Load data.
2. Select features.
3. Standardise data.
4. Run clustering.
5. Compute evaluation metrics.
6. Generate visualisations.
7. Export results.

This allows clustering analyses to be performed through a single function call while keeping the underlying components modular and reusable.

### Summary

Overall, `cluster_maker` separates **data preparation**, **clustering algorithms**, **evaluation**, and **visualisation** into independent modules, providing a clear and extensible framework for performing clustering analysis on tabular datasets.