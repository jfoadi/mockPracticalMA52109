###
## cluster_maker
## Agglomerative hierarchical clustering module
###

from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering

VALID_LINKAGES = {"ward", "complete", "average", "single"}


def agglomerative_clustering(
    X: np.ndarray,
    k: int,
    linkage: str = "ward",
    metric: str = "euclidean",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Perform agglomerative hierarchical clustering using scikit-learn.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Input feature matrix.
    k : int
        Number of clusters to form.
    linkage : {"ward", "complete", "average", "single"}, default "ward"
        Linkage criterion determining distance between sets of observations.
    metric : str, default "euclidean"
        Distance metric used to compute linkage. Must be "euclidean" when
        linkage="ward".

    Returns
    -------
    labels : ndarray of shape (n_samples,)
        Cluster label for each sample.
    centroids : ndarray of shape (k, n_features)
        Mean feature vector of each resulting cluster.
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if X.ndim != 2:
        raise ValueError("X must be a 2D array of shape (n_samples, n_features).")
    if not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer.")
    if k > X.shape[0]:
        raise ValueError("k cannot be larger than the number of samples.")
    if linkage not in VALID_LINKAGES:
        raise ValueError(
            f"Unknown linkage '{linkage}'. Choose from {sorted(VALID_LINKAGES)}."
        )
    if linkage == "ward" and metric != "euclidean":
        raise ValueError("Ward linkage requires metric='euclidean'.")

    model = AgglomerativeClustering(
        n_clusters=k,
        linkage=linkage,
        metric=metric,
    )
    labels = model.fit_predict(X)

    # Compute cluster means so the return signature matches kmeans/sklearn_kmeans
    centroids = np.array(
        [X[labels == cluster_id].mean(axis=0) for cluster_id in range(k)],
        dtype=float,
    )
    return labels, centroids