###
## cluster_maker
## Hannah Cossins - University of Bath
## December 2026
###

from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering

VALID_LINKAGES = ("ward", "complete", "average", "single")

def agglomerative_clustering(
    X: np.ndarray,
    k: int,
    linkage: str = "ward",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Hierarchical (agglomerative) clustering using scikit-learn.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    k : int
        Number of clusters.
    linkage : {"ward", "complete", "average", "single"}, default "ward"
        Rule used to decide which clusters to merge. "single" can follow
        long, non-spherical shapes; "ward" favours compact clusters.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (k, n_features)
        Mean of the points in each cluster. Agglomerative clustering has no
        centroids of its own; they are returned for consistency with kmeans.

    Raises
    ------
    TypeError
        If X is not a NumPy array.
    ValueError
        If X is not 2D, k is out of range, or linkage is not recognised.
    """

    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2:
        raise ValueError("X must be a 2D array of shape (n_samples, n_features).")
    if k <= 0 or k > X.shape[0]:
        raise ValueError("k must be between 1 and the number of samples.")
    if linkage not in VALID_LINKAGES:
        raise ValueError(f"linkage must be one of {VALID_LINKAGES}.")

    model = AgglomerativeClustering(n_clusters=k, linkage=linkage)
    labels = model.fit_predict(X)
    centroids = np.array([X[labels == c].mean(axis=0) for c in range(k)])
    return labels, centroids