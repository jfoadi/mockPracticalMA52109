import unittest

import numpy as np
import pandas as pd

from cluster_maker.preprocessing import select_features, standardise_features


class TestPreprocessing(unittest.TestCase):
    # Detects accidentally including labels/metadata or reordering features, which
    # can silently make a clustering result use the wrong input dimensions.
    def test_select_features_keeps_requested_order_without_changing_input(self):
        data = pd.DataFrame({"label": ["a", "b"], "height": [1.0, 2.0], "weight": [3.0, 4.0]})

        selected = select_features(data, ["weight", "height"])

        self.assertEqual(list(selected.columns), ["weight", "height"])
        self.assertEqual(selected.to_numpy().tolist(), [[3.0, 1.0], [4.0, 2.0]])
        selected.loc[0, "weight"] = 99.0
        self.assertEqual(data.loc[0, "weight"], 3.0)

    # Missing or text-valued feature columns must fail early with clear error types;
    # otherwise CSV metadata can reach numeric scaling and break or corrupt clustering.
    def test_select_features_rejects_missing_and_non_numeric_columns(self):
        data = pd.DataFrame({"measurement": [1.0, 2.0], "category": ["left", "right"]})

        with self.assertRaises(KeyError):
            select_features(data, ["absent"])
        with self.assertRaises(TypeError):
            select_features(data, ["category"])

    # Constant features occur in real datasets; scaling them must stay finite and
    # yield zeros rather than divide by zero and feed NaNs into the clustering step.
    def test_standardise_features_handles_constant_columns(self):
        X = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])

        scaled = standardise_features(X)

        self.assertTrue(np.isfinite(scaled).all())
        np.testing.assert_allclose(scaled.mean(axis=0), [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(scaled[:, 0].std(), 1.0, atol=1e-12)
        np.testing.assert_array_equal(scaled[:, 1], [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
