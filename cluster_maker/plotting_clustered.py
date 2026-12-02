###
## cluster_maker
## James Foadi - University of Bath
## November 2025
###

from __future__ import annotations

import os
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_clusters_2d(
    X: np.ndarray,
    labels: np.ndarray,
    centroids: Optional[np.ndarray] = None,
    title: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot clustered data in 2D using the first two features.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (k, n_features) or None
    title : str or None

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    if X.shape[1] < 2:
        raise ValueError("X must have at least 2 features for a 2D plot.")

    fig, ax = plt.subplots()
    scatter = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", alpha=0.9)

    if centroids is not None:
        # Get the colormap used for clusters
        cmap = plt.get_cmap("tab10")
        # Plot each centroid with the color of its cluster
        for i in range(len(centroids)):
            ax.scatter(
                centroids[i, 0],
                centroids[i, 1],
                marker="h",
                s=200,
                linewidths=2,
                c=[i],                    # <- use same “c” as labels
                cmap=scatter.cmap,        # <- same colormap
                norm=scatter.norm,        # <- same normalisation
                edgecolor="black",
                label="Centroids" if i == 0 else "",
            )
        ax.legend()

    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    if title:
        ax.set_title(title)

    fig.colorbar(scatter, ax=ax, label="Cluster label")
    fig.tight_layout()
    return fig, ax


def plot_elbow(
    k_values: List[int],
    inertias: List[float],
    title: str = "Elbow Curve",
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot inertia vs k (elbow method).

    Parameters
    ----------
    k_values : list of int
    inertias : list of float
    title : str, default "Elbow Curve"

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    if len(k_values) != len(inertias):
        raise ValueError("k_values and inertias must have the same length.")

    fig, ax = plt.subplots()
    ax.plot(k_values, inertias, marker="o")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia")
    ax.set_title(title)
    ax.grid(True)
    fig.tight_layout()
    return fig, ax


def plot_silhouette_scores(
    scores: Dict[int, float],
    best_k: Optional[int] = None,
    title: str = "Silhouette score by k",
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Bar chart of silhouette score against k.

    Parameters
    ----------
    scores : dict
        Mapping from k to silhouette score.
    best_k : int or None, default None
        If given, this bar is highlighted.
    title : str, default "Silhouette score by k"

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    if not scores:
        raise ValueError("scores must contain at least one k value.")

    k_values = list(scores)
    colours = ["tab:orange" if k == best_k else "tab:blue" for k in k_values]
    fig, ax = plt.subplots()
    ax.bar(k_values, list(scores.values()), color=colours)
    ax.set_xticks(k_values)
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score")
    ax.set_title(title)
    fig.tight_layout()
    return fig, ax


def plot_feature_pairs(
    data: pd.DataFrame,
    feature_cols: List[str],
    labels: Optional[np.ndarray] = None,
    title: Optional[str] = None,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Scatter plot of every pair of features, with histograms on the diagonal.

    plot_clusters_2d shows only two features; this shows all of them, so
    structure in higher-dimensional data can be seen. Points are coloured
    by cluster if labels are given.

    Parameters
    ----------
    data : pandas.DataFrame
    feature_cols : list of str
        At least two columns to plot.
    labels : ndarray of shape (n_samples,) or None
    title : str or None

    Returns
    -------
    fig, axes : matplotlib Figure and 2D array of Axes
    """
    if len(feature_cols) < 2:
        raise ValueError("feature_cols must contain at least two columns.")

    n = len(feature_cols)
    fig, axes = plt.subplots(n, n, figsize=(2.6 * n, 2.6 * n))
    for i, ci in enumerate(feature_cols):
        for j, cj in enumerate(feature_cols):
            ax = axes[i, j]
            if i == j:
                ax.hist(data[ci], bins=30, color="grey")
            elif labels is None:
                ax.scatter(data[cj], data[ci], s=6, color="steelblue", alpha=0.4)
            else:
                ax.scatter(data[cj], data[ci], s=6, c=labels, cmap="tab10", alpha=0.8)
            if i == n - 1:
                ax.set_xlabel(cj)
            if j == 0:
                ax.set_ylabel(ci)
            ax.tick_params(labelsize=7)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig, axes


def save_figure(
    fig: plt.Figure,
    output_dir: str,
    filename: str,
    verbose: bool = False,
) -> str:
    """
    Save a figure to output_dir/filename and close it.

    Closing the figure means plots never block or pile up in memory when
    a script makes many of them. The folder is created if needed.

    Parameters
    ----------
    fig : matplotlib Figure
    output_dir : str
    filename : str
    verbose : bool, default False
        If True, print the name of the saved file.

    Returns
    -------
    path : str
        Where the figure was saved.
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    if verbose:
        print(f"  saved {filename}")
    return path