###
## cluster_maker
## November 2026
###

from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering


def agglomerative_clustering(
    X: np.ndarray,
    k: int,
    linkage: str = "ward",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cluster samples with scikit-learn's agglomerative hierarchical algorithm.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Numeric input data.
    k : int
        Number of clusters.
    linkage : {"ward", "complete", "average", "single"}, default "ward"
        Linkage criterion used to merge clusters.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
        Cluster label assigned to each sample.
    centroids : ndarray of shape (k, n_features)
        Mean feature values for each cluster, ordered by label.
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array.")
    if not np.issubdtype(X.dtype, np.number) or np.iscomplexobj(X):
        raise TypeError("X must contain real numeric values.")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite values.")
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise TypeError("k must be an integer.")
    if k <= 0 or k > X.shape[0]:
        raise ValueError("k must be between 1 and the number of samples.")

    linkages = {"ward", "complete", "average", "single"}
    if linkage not in linkages:
        raise ValueError(f"linkage must be one of {sorted(linkages)}.")

    model = AgglomerativeClustering(n_clusters=int(k), linkage=linkage)
    labels = model.fit_predict(X)
    centroids = np.vstack([
        X[labels == cluster_id].mean(axis=0)
        for cluster_id in range(k)
    ])
    return labels, centroids
