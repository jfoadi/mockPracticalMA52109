"""Hierarchical agglomerative clustering helpers."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering


def agglomerative_clustering(
    X: np.ndarray,
    k: int,
    linkage: str = "ward",
    metric: str = "euclidean",
) -> Tuple[np.ndarray, np.ndarray]:
    """Cluster samples with scikit-learn's hierarchical agglomerative method.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Finite numeric observations to cluster.
    k : int
        Number of clusters to form.
    linkage : {"ward", "complete", "average", "single"}, default "ward"
        Linkage criterion used to merge clusters.
    metric : str, default "euclidean"
        Distance metric used to calculate linkage. Ward linkage requires
        Euclidean distance.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
        Cluster label assigned to each sample.
    centroids : ndarray of shape (k, n_features)
        Mean feature vector for each cluster. These means summarise the
        hierarchical clusters; they are not used to form the clusters.

    Raises
    ------
    TypeError
        If X is not a numeric NumPy array or k is not an integer.
    ValueError
        If X or the clustering parameters are invalid.
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a NumPy array.")
    if not np.issubdtype(X.dtype, np.number) or np.iscomplexobj(X):
        raise TypeError("X must contain real numeric values.")
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array of samples and features.")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite values.")

    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)):
        raise TypeError("k must be an integer.")
    if k < 1 or k > X.shape[0]:
        raise ValueError("k must be between 1 and the number of samples.")

    valid_linkages = {"ward", "complete", "average", "single"}
    if not isinstance(linkage, str) or linkage not in valid_linkages:
        raise ValueError(f"linkage must be one of {sorted(valid_linkages)}.")
    if not isinstance(metric, str) or not metric:
        raise ValueError("metric must be a non-empty string.")
    if metric == "precomputed":
        raise ValueError("metric='precomputed' is not supported; provide feature rows.")
    if linkage == "ward" and metric != "euclidean":
        raise ValueError("Ward linkage supports only the Euclidean metric.")

    # Cast once to a floating array to give sklearn a consistent numeric input.
    X_numeric = np.asarray(X, dtype=float)
    if not np.isfinite(X_numeric).all():
        raise ValueError("X must remain finite when converted to floating point.")

    try:
        # `metric` is the current scikit-learn parameter name.
        model = AgglomerativeClustering(
            n_clusters=int(k),
            linkage=linkage,
            metric=metric,
        )
    except TypeError as error:
        # Older scikit-learn releases called this parameter `affinity`.
        if "metric" not in str(error):
            raise
        model = AgglomerativeClustering(
            n_clusters=int(k),
            linkage=linkage,
            affinity=metric,
        )
    labels = model.fit_predict(X_numeric)

    # Provide cluster means to match the labels/centroids convention used by
    # the other package algorithms and to support common plotting/evaluation.
    centroids = np.vstack(
        [X_numeric[labels == cluster_id].mean(axis=0) for cluster_id in range(k)]
    )
    return labels, centroids
