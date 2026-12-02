###
## cluster_maker: agglomerative (hierarchical) clustering
## James Foadi - University of Bath
## November 2025
###

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import kneighbors_graph

VALID_LINKAGES = ("ward", "complete", "average", "single")


def _validate_input(X: np.ndarray, k: int, linkage: str, metric: str) -> None:
    """
    Check the inputs shared by all functions in this module.
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2:
        raise ValueError("X must be a 2D array of shape (n_samples, n_features).")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must not contain NaN or infinite values.")
    if not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError("k must be a positive integer.")
    if k > X.shape[0]:
        raise ValueError("k cannot be larger than the number of samples.")
    if linkage not in VALID_LINKAGES:
        raise ValueError(f"linkage must be one of {VALID_LINKAGES}.")
    if linkage == "ward" and metric != "euclidean":
        raise ValueError("Ward linkage only supports the 'euclidean' metric.")


def compute_centroids(X: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """
    Compute the mean of the points in each cluster.

    Agglomerative clustering does not produce centroids, so they are
    computed here to keep the same (labels, centroids) output as kmeans().
    """
    n_features = X.shape[1]
    centroids = np.zeros((k, n_features), dtype=float)
    for cluster_id in range(k):
        mask = labels == cluster_id
        if np.any(mask):
            centroids[cluster_id] = X[mask].mean(axis=0)
    return centroids


def agglomerative_clustering(
    X: np.ndarray,
    k: int,
    linkage: str = "ward",
    metric: str = "euclidean",
    n_neighbors: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Hierarchical clustering using scikit-learn's AgglomerativeClustering.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    k : int
        Number of clusters.
    linkage : {"ward", "complete", "average", "single"}, default "ward"
        Rule for merging clusters. "ward" suits compact, roughly spherical
        clusters. "single" follows chains of nearby points, so it can find
        non-convex shapes such as rings or moons.
    metric : str, default "euclidean"
        Distance metric. Ward linkage requires "euclidean".
    n_neighbors : int or None, default None
        If given, only merge clusters that are linked in a k-nearest-neighbours
        graph with this many neighbours. This keeps merges local and makes
        the result more robust to noise between nearby structures.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (k, n_features)
        Mean of each cluster (for compatibility with kmeans()).
    """
    _validate_input(X, k, linkage, metric)

    connectivity = None
    if n_neighbors is not None:
        if n_neighbors <= 0 or n_neighbors >= X.shape[0]:
            raise ValueError("n_neighbors must be between 1 and n_samples - 1.")
        connectivity = kneighbors_graph(X, n_neighbors=n_neighbors, include_self=False)

    model = AgglomerativeClustering(
        n_clusters=k,
        linkage=linkage,
        metric=metric,
        connectivity=connectivity,
    )
    labels = model.fit_predict(X)
    centroids = compute_centroids(X, labels, k)
    return labels, centroids
