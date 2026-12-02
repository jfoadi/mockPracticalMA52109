import unittest

import numpy as np
import pandas as pd

from cluster_maker.preprocessing import select_features, standardise_features


class TestPreprocessing(unittest.TestCase):
    # Catch selecting the wrong columns or modifying the source table, which can leak identifiers into clustering.
    def test_select_features_returns_requested_columns_without_changing_input(self):
        data = pd.DataFrame({
            "temperature": [10.0, 20.0, 30.0],
            "pressure": [100.0, 200.0, 300.0],
            "record_id": [101, 102, 103],
        })
        original = data.copy(deep=True)

        selected = select_features(data, ["pressure", "temperature"])

        self.assertEqual(list(selected.columns), ["pressure", "temperature"])
        pd.testing.assert_frame_equal(selected, data[["pressure", "temperature"]])
        pd.testing.assert_frame_equal(data, original)

    # Catch accidental use of labels or text fields as numeric distances in the clustering algorithm.
    def test_select_features_rejects_non_numeric_columns(self):
        data = pd.DataFrame({"measurement": [1.0, 2.0], "group": ["north", "south"]})

        with self.assertRaises(TypeError):
            select_features(data, ["measurement", "group"])

    # Catch scaling regressions that let large-unit features dominate Euclidean distance calculations.
    def test_standardise_features_centres_and_scales_each_feature(self):
        features = np.array([[1.0, 100.0], [2.0, 300.0], [3.0, 500.0]])

        scaled = standardise_features(features)

        np.testing.assert_allclose(scaled.mean(axis=0), [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(scaled.std(axis=0), [1.0, 1.0], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
