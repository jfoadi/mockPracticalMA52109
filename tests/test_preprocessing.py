###
## cluster_maker - tests for preprocessing.py
###
"""
Unit tests for cluster_maker.preprocessing.

Checks the two preprocessing steps the clustering pipeline relies on:
standardising features so they are on a comparable scale, and selecting
only valid numeric feature columns.

Run from the project root with:
    python -m pytest tests/test_preprocessing.py -v
"""

import unittest

import numpy as np
import pandas as pd

from cluster_maker.preprocessing import select_features, standardise_features


class TestPreprocessing(unittest.TestCase):
    """Tests for select_features and standardise_features."""

    # k-means uses Euclidean distance, so if one feature is on a much bigger
    # scale (here ~1000s vs ~1s) it will decide the clusters on its own.
    # standardise_features is meant to stop that, so check that every column
    # really comes out with mean 0 and std 1, not just that the shape is right.
    def test_standardise_puts_features_on_same_scale(self):
        """Each standardised column should have mean 0 and std 1."""
        rng = np.random.RandomState(0)
        X = np.column_stack([
            rng.normal(loc=5000.0, scale=1000.0, size=200),
            rng.normal(loc=0.5, scale=0.1, size=200),
        ])

        X_scaled = standardise_features(X)

        self.assertEqual(X_scaled.shape, X.shape)
        np.testing.assert_allclose(X_scaled.mean(axis=0), 0.0, atol=1e-10)
        np.testing.assert_allclose(X_scaled.std(axis=0), 1.0, atol=1e-10)

    # A column that never changes has zero variance. If standardising divides
    # by that zero we get NaNs, and NaNs would then break the distance
    # calculations in k-means. Check the output is still finite.
    def test_standardise_constant_column_gives_no_nans(self):
        """A zero-variance column should become zeros, not NaN or inf."""
        X = np.array([
            [1.0, 7.0],
            [2.0, 7.0],
            [3.0, 7.0],
            [4.0, 7.0],
        ])

        X_scaled = standardise_features(X)

        self.assertTrue(np.all(np.isfinite(X_scaled)))
        # the constant column carries no information, so it should become all zeros
        np.testing.assert_allclose(X_scaled[:, 1], 0.0)

    # If a text column (e.g. a name or category label) is passed as a feature
    # by mistake, the pipeline should stop straight away with a clear error
    # naming the bad column, rather than failing later in a confusing way
    # when the data is converted to floats for clustering.
    def test_select_features_rejects_non_numeric_column(self):
        """Selecting a text column should raise a TypeError naming it."""
        df = pd.DataFrame({
            "x": [1.0, 2.0, 3.0],
            "y": [4.0, 5.0, 6.0],
            "label": ["a", "b", "c"],
        })

        # numeric columns on their own should be fine
        X_df = select_features(df, ["x", "y"])
        self.assertEqual(list(X_df.columns), ["x", "y"])

        with self.assertRaises(TypeError) as ctx:
            select_features(df, ["x", "label"])
        self.assertIn("label", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
