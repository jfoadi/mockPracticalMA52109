###
## cluster_maker
## Agglomerative (hierarchical) clustering
###
"""
Agglomerative clustering for cluster_maker, built on scikit-learn's
AgglomerativeClustering.

Each point starts in its own cluster, and the two closest clusters are
merged repeatedly until n_clusters remain. How "closest" is measured is set
by the linkage. Unlike k-means, this does not assume round clusters, so
with a suitable linkage or feature it can find elongated or curved shapes.

Like kmeans and sklearn_kmeans, agglomerative_clustering returns
(labels, centroids), so its output can be passed straight to
compute_inertia, silhouette_score_sklearn and plot_clusters_2d.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import kneighbors_graph

VALID_LINKAGES = ("ward", "complete", "average", "single")


def _check_inputs(X: np.ndarray, n_clusters: int, linkage: str) -> None:
    """Raise a clear error if X, n_clusters or linkage are not usable."""
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2:
        raise ValueError("X must be 2D with shape (n_samples, n_features).")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinite values; clean the data first.")
    if not isinstance(n_clusters, (int, np.integer)) or n_clusters < 1:
        raise ValueError("n_clusters must be a positive integer.")
    if n_clusters > X.shape[0]:
        raise ValueError("n_clusters cannot be larger than the number of samples.")
    if linkage not in VALID_LINKAGES:
        raise ValueError(f"linkage must be one of {VALID_LINKAGES}, got '{linkage}'.")


def cluster_means(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """
    Mean of the points in each cluster.

    Agglomerative clustering has no centroids of its own, so the cluster
    means are used in their place to keep the same output as kmeans.

    Returns
    -------
    centroids : ndarray of shape (n_clusters, n_features)
    """
    return np.vstack([X[labels == c].mean(axis=0) for c in np.unique(labels)])


def agglomerative_clustering(
    X: np.ndarray,
    n_clusters: int,
    linkage: str = "ward",
    n_neighbors: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Agglomerative (hierarchical) clustering using scikit-learn.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    n_clusters : int
        Number of clusters to stop merging at.
    linkage : {"ward", "complete", "average", "single"}, default "ward"
        How the distance between two clusters is measured:
        - "ward": merge the pair that least increases within-cluster variance
          (compact, similar-sized clusters);
        - "complete": largest distance between their points;
        - "average": average distance between their points;
        - "single": smallest distance between their points (follows chains
          and curved shapes, but sensitive to noise between clusters).
    n_neighbors : int or None, default None
        If given, only clusters that are neighbours in a k-nearest-neighbour
        graph of X may be merged. This helps follow curved or elongated
        clusters. Must be between 1 and n_samples - 1.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (n_clusters, n_features)
        Mean of each cluster (see cluster_means).

    Raises
    ------
    TypeError
        If X is not a NumPy array.
    ValueError
        If X is not 2D or contains NaN/inf, or if n_clusters, linkage or
        n_neighbors are invalid.
    """
    _check_inputs(X, n_clusters, linkage)

    connectivity = None
    if n_neighbors is not None:
        if not 1 <= n_neighbors < X.shape[0]:
            raise ValueError("n_neighbors must be between 1 and n_samples - 1.")
        connectivity = kneighbors_graph(X, n_neighbors=n_neighbors, include_self=False)

    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage,
        connectivity=connectivity,
    )
    labels = model.fit_predict(X)
    centroids = cluster_means(X, labels)
    return labels, centroids
