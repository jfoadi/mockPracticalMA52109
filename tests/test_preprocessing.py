###
## cluster_maker - test file
## Hannah Cossins - University of Bath
## December 2026
###

import unittest

import numpy as np
import pandas as pd

from cluster_maker.preprocessing import (
    select_features, 
    standardise_features
    )

class TestPreprocessing(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[1.0,1000.0],[2.0,2000.0],[3.0,3000.0]])


    # Detects standardisation that is missing or applied to the wrong axis:
    # features on different scales should still end up with mean = 0 and std = 1.
    def test_standardisation_equalises_features(self):
        X = standardise_features(self.X)

        col_means = X.mean(axis=0)
        col_stds = X.std(axis=0)

        self.assertTrue(np.allclose(col_means, 0.0))
        self.assertTrue(np.allclose(col_stds, 1.0))


    # Detects text (non-numeric) columns slipping into the features: k-means needs
    # numeric distances, so these must be rejected early with a clear TypeError
    # instead of crashing later or producing meaningless clusters.
    def test_non_numeric_columns_rejected(self):
        df = pd.DataFrame({
            "x": [1.0,2.0,3.0],
            "name": ["a","b","c"]
        })
        
        with self.assertRaises(TypeError):
            select_features(df, ["x", "name"])


    # Detects requested feature names that don't exist in the data (e.g. a typo or
    # the wrong CSV): selection must fail immediately with a KeyError rather than
    # letting the pipeline run on the wrong or incomplete set of features. 

    def test_missing_columns_are_caught(self):
        df = pd.DataFrame({
            "x": [1.0, 2.0, 3.0],
            "y": [10.0, 20.0, 30.0]
        })

        with self.assertRaises(KeyError):
            select_features(df, ["x","y","z"])

if __name__ == "__main__":
    unittest.main()