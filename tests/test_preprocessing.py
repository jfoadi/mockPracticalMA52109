import unittest
import numpy as np
import pandas as pd

from cluster_maker.preprocessing import select_features, standardise_features


class TestPreprocessing(unittest.TestCase):
    # Detects a bug where non-numeric columns (e.g., string labels or IDs) slip past
    # feature selection and cause cryptic failures in downstream Euclidean distance
    # calculations, or where select_features returns a view that mutates the input DataFrame.
    def test_select_features_rejects_non_numeric_and_returns_copy(self):
        df = pd.DataFrame(
            {
                "x": [1.0, 2.0, 3.0],
                "y": [4.0, 5.0, 6.0],
                "label": ["a", "b", "c"],
            }
        )

        with self.assertRaises(TypeError):
            select_features(df, ["x", "label"])

        selected = select_features(df, ["x", "y"])
        self.assertEqual(list(selected.columns), ["x", "y"])
        selected.iloc[0, 0] = 999.0
        self.assertEqual(df.loc[0, "x"], 1.0)

    # Detects a bug where missing or mistyped column names are silently ignored or
    # mishandled instead of raising KeyError, which would otherwise cause clustering
    # to run on an unintended subset of features.
    def test_select_features_missing_column_raises_key_error(self):
        df = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})

        with self.assertRaises(KeyError):
            select_features(df, ["x", "nonexistent_col"])

    # Detects a bug where standardisation fails to equalise features of vastly different
    # scales (allowing large-scale features to dominate k-means Euclidean distances),
    # mutates the input array in-place, or produces NaN/inf on a constant feature column.
    def test_standardise_features_scales_and_handles_constant_column(self):
        X = np.array(
            [
                [1000.0, 0.001, 5.0],
                [2000.0, 0.002, 5.0],
                [3000.0, 0.003, 5.0],
                [4000.0, 0.004, 5.0],
            ],
            dtype=float,
        )
        X_original = X.copy()

        X_scaled = standardise_features(X)

        self.assertEqual(X_scaled.shape, X.shape)
        np.testing.assert_array_equal(X, X_original)
        self.assertTrue(np.all(np.isfinite(X_scaled)))

        # Non-constant columns should have mean ~0 and population std ~1
        np.testing.assert_allclose(X_scaled[:, :2].mean(axis=0), [0.0, 0.0], atol=1e-7)
        np.testing.assert_allclose(X_scaled[:, :2].std(axis=0, ddof=0), [1.0, 1.0], atol=1e-7)

        # Constant column should be mapped cleanly to zeros rather than NaN/inf
        np.testing.assert_allclose(X_scaled[:, 2], np.zeros(X.shape[0]), atol=1e-7)


if __name__ == "__main__":
    unittest.main()