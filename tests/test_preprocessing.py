###
# cluster_maker - test_preprocessing.py
#
# Manav Chauhan - University of Bath
# 02-12-2026.
#
# Unit tests for preprocessing.py
#
###

import unittest

import numpy as np
import pandas as pd

from cluster_maker.preprocessing import (
    select_features,
    standardise_features,
)


class TestPreprocessing(unittest.TestCase):
    def setUp(self):
        """Representative clustering dataset."""
        # Using a slice from demo_data.csv
        self.df = pd.DataFrame(
            {
                "x1": [29.9, -0.2, -9.5, -1.8, -9.7],
                "x2": [3.5, -0.8, -5.4, -0.8, -3.7],
                "x3": [-20.2, -0.2, 20.3, 1.2, 19.5],
            }
        )

    # Error Handling test (1/2):
    # Detects requesting a column that does not exist.
    # Since clustering should fail early rather than producing results
    # based on incomplete or incorrect column.
    def test_select_features_raises_keyerror_for_missing_column(self):

        # Asserting correct Error thrown.
        with self.assertRaises(KeyError):
            select_features(self.df, ["x1", "missing_column"])

    # Error Handling test (2/2):
    # Detects accidental inclusion of non-numerical in the clustering features.
    # Non-numeric features must be rejected before clustering begins.
    def test_select_features_rejects_non_numeric_columns(self):

        df = self.df.copy()
        df["category"] = ["A", "B", "C", "D", "E"]

        # Asserting correct Error thrown.
        with self.assertRaises(TypeError):
            select_features(df, ["x1", "category"])

    # Checks whether  selection returns the right columns and orders.
    def test_select_features_returns_requested_columns(self):

        result = select_features(self.df, ["x3", "x1"])

        # Asserting correct indexes and orders.
        self.assertEqual(
            list(result.columns),
            ["x3", "x1"]
        )
        # Asserting correct shape
        self.assertEqual(result.shape, (len(self.df), 2))


if __name__ == "__main__":
    unittest.main()
