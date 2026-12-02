# cluster_maker
`cluster_maker` is a Python package for preparing data, running clustering
algorithms, evaluating cluster quality, and visualising results. It includes
K-means and agglomerative clustering, along with utilities for generating and
analysing datasets.

## Allowed libraries
The package only uses:

- Python standard library  
- NumPy  
- pandas  
- matplotlib  
- SciPy  
- scikit-learn  

No other third-party libraries are required and/or are permitted.

## Main features
- Generate synthetic clustered datasets and calculate descriptive statistics
  and feature correlations.
- Select and standardise numeric features, then run manual or scikit-learn
  K-means and agglomerative clustering.
- Evaluate clusterings with inertia and silhouette scores, create cluster and
  elbow plots, and export labelled data to CSV.

## Package root directory structure
- `cluster_maker/` - Package directory  
- `demo/` – example scripts  
- `data/` - csv data file used by the example scripts
- `tests/` – basic unit tests using the standard library `unittest`

## Installation (local use)
From the root directory of the project (the directory containing `pyproject.toml`), run:

```bash
python -m pip install -e .
```

This installs the package in editable mode, making `cluster_maker` available for import. Changes to the Python source files take effect without reinstalling the package, so you can modify the code and re-run tests or demos directly.

Make sure you have activated the intended Python environment before installing the package.

## Running the tests
From the project root, run the tests with Python's built-in `unittest` framework:

```bash
python -m unittest discover -s tests -v
```

This discovers and runs the test files in the `tests/` directory and displays
the results.

## Running the demos
From the project root, run any demo with Python:

```bash
python demo/cluster_plot.py
python demo/simulated_clustering.py
python demo/demo_agglomerative.py
```

Each demo uses its corresponding CSV file in `data/` by default. To use a
different CSV file, pass its path as the optional first argument, for example:

```bash
python demo/demo_agglomerative.py path/to/input.csv
```

Plots and labelled CSV files are saved in `demo_output/`, relative to the
current working directory.

## Notes on pyproject.toml and the *.egg-info directory
This project includes a small file named pyproject.toml.
You do not need to open or edit it. Its only purpose is to tell Python/pip
that this folder is a valid installable package. Without it, the command
`python -m pip install -e .` would fail.

When you run the installation command, pip automatically creates a directory
called something like:

`cluster_maker.egg-info/`

This folder contains package metadata used internally by Python (file lists,
version information, etc.). It is generated automatically and should not be
edited.
