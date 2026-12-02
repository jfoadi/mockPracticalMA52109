###
## Task 2 explanation
###

### 1. What was wrong with the original script and how it was fixed 
# The original script contained a logical error on line 62 : 'k=min(k,3)'.
# The main loop (line 55) is designed to iterate through the values 'k=2,3,4,5'. However, the 'min(k,3)'function forces the value of 'k' to never exceed 3.
# This meant that when the loop reached 4 and 5, the algorithm was still actually running with 'k=3'. This caused the script to overwrite the output files (both '.csv' and '.png') for 'k=4' and 'k=5'with duplicate data from 'k=3'. 

## The fix : I removed the line 'k=min(k,3)'. The script now correctly passes the true value of 'k' to the clustering algorithm for each iteration.


### 2. What the corrected demo script now does
# The corrected script loads 'demo_data.csv' (which contains numeric columns 'x1', 'x2', and 'x3'). It selects the first two numeric columns ('x1' and 'x2') for 2D plotting. 
# It then runs the K-Means clustering algorithm for 'k = 2, 3, 4, and 5'. For each value of 'k', it:
# a. Saves a scatter plot of the clustered data to the 'demo_output' folder (e.g., 'fig_cluster_2.png', 'fig_cluster_3.png', etc.).
# b. Collects performance metrics, including the Silhouette score.
# c.  Saves a summary CSV of all metrics across the different values of 'k'.
# d.  Generates a final bar chart comparing the Silhouette scores to help the user choose the optimal 'k'.


### 3. Overview of the 'cluster_maker' package
# The 'cluster_maker' package is an educational Python library designed to generate synthetic clustered data, run clustering algorithms, evaluate results, and produce plots. Its main components are:
# a. **'preprocessing'**: Handles data preparation, such as selecting features and standardising data (scaling).
# b. **'algorithms'**: Contains the core clustering logic, including a manual K-Means implementation and a wrapper for `scikit-learn`'s K-Means.
# c. **'evaluation'**: Provides tools to assess clustering quality, such as computing inertia and Silhouette scores.
# d. **'plotting_clustered'**: Contains functions to visualise the clusters and the elbow curve.
# e. **'interface'**: A high-level function (`run_clustering`) that ties everything together, making it easy to run the full pipeline from data input to final plot output.
