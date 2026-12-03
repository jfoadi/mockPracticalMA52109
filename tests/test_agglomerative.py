import os
import tempfile
import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker.agglomerative import agglomerative_clustering
from cluster_maker.interface import run_clustering


class TestAgglomerative(unittest.TestCase):
    def test_separates_well_spaced_clusters_and_computes_centroids(self):
        rng = np.random.RandomState(42)
        c0 = rng.normal(loc=[0.0, 0.0], scale=0.2, size=(20, 2))
        c1 = rng.normal(loc=[10.0, 10.0], scale=0.2, size=(20, 2))
        c2 = rng.normal(loc=[-10.0, 10.0], scale=0.2, size=(20, 2))
        X = np.vstack([c0, c1, c2])

        labels, centroids = agglomerative_clustering(X, k=3, linkage="ward")

        self.assertEqual(labels.shape, (60,))
        self.assertEqual(centroids.shape, (3, 2))
        self.assertEqual(len(np.unique(labels)), 3)

        # Each true block of 20 points should share one label
        self.assertEqual(len(np.unique(labels[:20])), 1)
        self.assertEqual(len(np.unique(labels[20:40])), 1)
        self.assertEqual(len(np.unique(labels[40:])), 1)

        # Returned centroids should equal the mean of points in each cluster
        for cluster_id in range(3):
            expected_mean = X[labels == cluster_id].mean(axis=0)
            np.testing.assert_allclose(centroids[cluster_id], expected_mean, atol=1e-7)

    def test_single_linkage_separates_concentric_circles(self):
        angles = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        inner = np.column_stack([np.cos(angles), np.sin(angles)])
        outer = np.column_stack([5.0 * np.cos(angles), 5.0 * np.sin(angles)])
        X = np.vstack([inner, outer])

        labels, centroids = agglomerative_clustering(X, k=2, linkage="single")

        self.assertEqual(labels.shape, (80,))
        self.assertEqual(centroids.shape, (2, 2))
        self.assertEqual(len(np.unique(labels[:40])), 1)
        self.assertEqual(len(np.unique(labels[40:])), 1)
        self.assertNotEqual(labels[0], labels[40])

    def test_invalid_inputs_raise_appropriate_errors(self):
        X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])

        with self.assertRaises(TypeError):
            agglomerative_clustering([[0.0, 0.0], [1.0, 1.0]], k=2)

        with self.assertRaises(ValueError):
            agglomerative_clustering(np.array([1.0, 2.0, 3.0]), k=2)

        with self.assertRaises(ValueError):
            agglomerative_clustering(X, k=0)

        with self.assertRaises(ValueError):
            agglomerative_clustering(X, k=4)

        with self.assertRaises(ValueError):
            agglomerative_clustering(X, k=2, linkage="invalid_linkage")

        with self.assertRaises(ValueError):
            agglomerative_clustering(X, k=2, linkage="ward", metric="manhattan")

    def test_interface_run_clustering_integration(self):
        df = pd.DataFrame(
            {
                "x": [0.0, 0.1, 0.2, 10.0, 10.1, 10.2],
                "y": [0.0, -0.1, 0.1, 10.0, 9.9, 10.1],
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "sample.csv")
            df.to_csv(csv_path, index=False)

            result = run_clustering(
                input_path=csv_path,
                feature_cols=["x", "y"],
                algorithm="agglomerative",
                k=2,
                standardise=True,
                compute_elbow=False,
            )

            self.assertIn("labels", result)
            self.assertIn("centroids", result)
            self.assertIn("metrics", result)
            self.assertEqual(result["labels"].shape, (6,))
            self.assertEqual(result["centroids"].shape, (2, 2))
            self.assertIsNotNone(result["metrics"]["silhouette"])
            plt.close(result["fig_cluster"])


if __name__ == "__main__":
    unittest.main()