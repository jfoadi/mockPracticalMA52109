import pytest
import pandas as pd
import numpy as np
from cluster_maker.preprocessing import select_features, standardise_features

def test_select_features_missing_column():
    """
    Real problem: In real usage, a user might mistype a column name 
    (e.g., 'length' instead of 'length_cm'). If the pipeline silently 
    ignores this, the clustering runs on the wrong data. This test detects 
    that failure by ensuring a clear KeyError is raised for missing columns.
    """
    # Create a dummy DataFrame
    df = pd.DataFrame({'x1': [1, 2, 3], 'x2': [4, 5, 6]})
    
    # We ask for a column ('x3') that does not exist
    with pytest.raises(KeyError):
        select_features(df, ['x1', 'x3'])

def test_select_features_non_numeric():
    """
    Real problem: Clustering algorithms (like K-Means) can only calculate 
    distances between numbers. If a user accidentally includes a string 
    column (e.g., a 'label' column), it will cause a cryptic crash deep 
    in scikit-learn. This test detects the issue early by ensuring a 
    TypeError is raised before any calculation happens.
    """
    # Create a DataFrame with a text column
    df = pd.DataFrame({'x1': [1.0, 2.0], 'x2': [3.0, 4.0], 'category': ['A', 'B']})
    
    # We ask for a text column
    with pytest.raises(TypeError):
        select_features(df, ['x1', 'category'])

def test_standardise_features_correctness():
    """
    Real problem: If features are not standardised correctly, 
    variables with larger scales (e.g., salary) will unfairly dominate 
    the distance calculations compared to smaller scales (e.g., age). 
    This test ensures the StandardScaler correctly transforms the data 
    to have a mean of 0 and a standard deviation of 1 for every feature.
    """
    # Create a simple array
    X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    
    # Run the function
    X_scaled = standardise_features(X)
    
    # Check that the mean of each column is almost 0 (using np.isclose to handle floating point errors)
    assert np.allclose(X_scaled.mean(axis=0), 0.0)
    
    # Check that the standard deviation of each column is almost 1
    assert np.allclose(X_scaled.std(axis=0), 1.0)