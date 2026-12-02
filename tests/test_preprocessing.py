###
## cluster_maker - test file
## November 2026
###

import unittest

import numpy as np
import pandas as pd

from cluster_maker.preprocessing import select_features, standardise_features


class TestPreprocessing(unittest.TestCase):
    # Real datasets may include text labels that should not block numeric feature selection.
    def test_select_numeric_features_from_mixed_dataframe(self):
        data = pd.DataFrame({
            "measurement": [1.5, 2.5],
            "category": ["control", "treatment"],
            "count": [10, 20],
        })

        selected = select_features(data, ["measurement", "count"])

        self.assertEqual(list(selected.columns), ["measurement", "count"])
        np.testing.assert_array_equal(
            selected.to_numpy(),
            np.array([[1.5, 10.0], [2.5, 20.0]]),
        )

    # Selection should preserve the order of requested columns.
    def test_select_features_preserves_requested_column_order(self):
        data = pd.DataFrame({
            "first": [1.0, 2.0],
            "second": [10.0, 20.0],
            "third": [100.0, 200.0],
        })

        selected = select_features(data, ["third", "first"])

        self.assertEqual(list(selected.columns), ["third", "first"])
        np.testing.assert_array_equal(
            selected.to_numpy(),
            np.array([[100.0, 1.0], [200.0, 2.0]]),
        )

    # Normalisation should result in zero mean and unit variance.
    def test_standardise_features_has_zero_mean_and_unit_variance(self):
        X = np.random.RandomState(0).normal(
            loc=[10.0, -3.0],
            scale=[5.0, 0.2],
            size=(100, 2),
        )

        X_scaled = standardise_features(X)

        np.testing.assert_allclose(X_scaled.mean(axis=0), np.zeros(2), atol=1e-10)
        np.testing.assert_allclose(X_scaled.var(axis=0), np.ones(2), atol=1e-10)


if __name__ == "__main__":
    unittest.main()
