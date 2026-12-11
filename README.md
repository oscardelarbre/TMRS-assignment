## Scalable Product Duplicate Detection Using Title Shingles and LSH

This Github repository contains the code for the paper "Scalable Product Duplicate Detection Using Title Shingles and LSH". It was written in Python.

The goal is to detect duplicate products (in this case TVs) across different Web shops. To do this, we represent each product by the character shingles of its cleaned title and then use MinHash and locality-sensitive hashing (LSH) to group similar pairs. Finally, we apply the Multi-component Similarity Method (MSM) to compare these candidate pairs more thoroughly and determine which are duplicates. This repository also contains code for MSM on all pairs, MSMP and MSMP+, to which we compare the results of our method.

## Installation instructions

### Installation
1. Clone the repository
```git clone https://github.com/oscardelarbre/TMRS-assignment.git```
2. Go to the project folder
```cd TMRS-assignment```
3. Install the Python packages
```pip install -r requirements.txt```

### Running the code
Run the scripts from the project folder, in this order:
1. ```python3 run_msm_all_pairs.py```
2. ```python3 run_shingles_msm.py```
3. ```python3 run_msmp.py```
4. ```python3 analysis/auc_comparison.py```, ```python3 analysis/diagnostics.py``` and ```python3 analysis/plot_results.py```
