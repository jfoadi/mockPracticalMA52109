"""Hierarchical clustering utilities backed by scikit-learn."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering


def agglomerative_clustering(
    X: np.ndarray,
    n_clusters: int = 2,
    linkage: str = "ward",
) -> Tuple[np.ndarray, np.ndarray]:
    """Cluster observations hierarchically and return labels and cluster means.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Finite numeric observations to cluster.
    n_clusters : int, default 2
        Requested number of clusters.
    linkage : {"ward", "complete", "average", "single"}, default "ward"
        Linkage criterion used to build the hierarchy. Ward linkage minimises
        within-cluster variance and is restricted to Euclidean distance.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
        Cluster label for each observation.
    centroids : ndarray of shape (n_clusters, n_features)
        Mean feature vector for each cluster, ordered by label.

    Raises
    ------
    TypeError
        If X is not a NumPy array.
    ValueError
        If X or the clustering parameters are invalid.
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array.")
    if X.shape[0] < 2 or X.shape[1] < 1:
        raise ValueError("X must contain at least two samples and one feature.")
    if not np.issubdtype(X.dtype, np.number):
        raise TypeError("X must contain numeric values.")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite values.")
    if not isinstance(n_clusters, (int, np.integer)) or isinstance(n_clusters, bool):
        raise TypeError("n_clusters must be an integer.")
    if n_clusters < 1 or n_clusters > X.shape[0]:
        raise ValueError("n_clusters must be between 1 and the number of samples.")
    if linkage not in {"ward", "complete", "average", "single"}:
        raise ValueError("linkage must be 'ward', 'complete', 'average', or 'single'.")

    model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    labels = model.fit_predict(X)
    centroids = np.vstack([X[labels == label].mean(axis=0) for label in range(n_clusters)])
    return labels, centroids
