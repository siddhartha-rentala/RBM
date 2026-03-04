# RBM

Restricted Boltzmann Machine (RBM) research code for market-data modeling and downstream backtesting utilities, reproduces the Market Data Generator paper by Kondratiev et al. 

This research has further been extended to conditional RBMs. Paper: https://arxiv.org/abs/2512.21823

## Overview

This repository contains:

- A **Bernoulli RBM implementation in PyTorch** (`RBM/bernoulli_rbm.py`)
- A **data preprocessing pipeline** that converts return series into binary inputs for RBM training
- A **walk-forward backtesting module** for linear-model prediction and portfolio construction (`RBM/backtest.py`)
- Research notebooks and sample datasets for experimentation

The code appears to be built for quantitative-finance experimentation, including synthetic data generation and strategy evaluation.

## Repository Structure

```text
README.md
RBM/
  # Training Hyperparameters.txt
  backtest.py
  bernoulli_rbm.ipynb
  bernoulli_rbm.py
  final_scaled_data.csv
  non-normalized-set.csv
  rbm_prototype.ipynb
```

## Core Components

### 1) Data Processing (`KondratyevDataProcessor`)

Located in `RBM/bernoulli_rbm.py`.

Pipeline highlights:

1. Drops `Dates` column (if present)
2. Computes rolling volatility regime flags (binary)
3. Standardizes returns with `StandardScaler`
4. Clips z-scores to a configurable range (default ±5)
5. Maps to integer range and converts each feature to fixed-width binary representation (default 16 bits)
6. Concatenates binary return bits and volatility flags

Also includes `inverse_transform(...)` to map generated binary samples back into real-valued return space.

### 2) RBM Model (`BernoulliRBM`)

Located in `RBM/bernoulli_rbm.py`.

Features:

- Bernoulli visible/hidden units
- CD-1 style contrastive divergence update (`contrastive_divergence_step`)
- Momentum and weight decay
- Data-driven visible-bias initialization (`initialize_visible_biases`)
- Gibbs-sampling based synthetic generation (`generate`)

### 3) Backtesting Utilities

Located in `RBM/backtest.py`.

Includes:

- `run_linear_backtest(...)`: walk-forward ElasticNetCV backtest with blackout + embargo logic
- `construct_equal_weighted_portfolio(...)`: equal-weight portfolio construction over top-ranked stocks
- Additional analytics/helper routines in the same file

## Requirements

Install Python dependencies (minimum set inferred from code):

```bash
pip install numpy pandas scikit-learn torch
```

Optional (for notebooks/analysis):

```bash
pip install jupyter matplotlib seaborn
```

## Quick Start

### A) RBM Data Preparation + Training Skeleton

```python
import pandas as pd
import torch
from RBM.bernoulli_rbm import KondratyevDataProcessor, BernoulliRBM

# Load your returns dataframe
df = pd.read_csv("RBM/non-normalized-set.csv")

# 1) Prepare binary training matrix
processor = KondratyevDataProcessor(n_bits=16, window_size=63, sigma_clip=5.0)
binary_matrix = processor.prepare_data(df)

# 2) Build RBM
data_tensor = torch.tensor(binary_matrix, dtype=torch.float32)
rbm = BernoulliRBM(
	n_visible=data_tensor.shape[1],
	n_hidden=128,
	learning_rate=0.01,
	momentum=0.5,
	weight_decay=0.0002,
)

# Optional recommended initialization
rbm.initialize_visible_biases(data_tensor)

# 3) One training step example
error = rbm.contrastive_divergence_step(data_tensor[:32])
print("Batch reconstruction error:", float(error))
```

### B) Generate Synthetic Samples

```python
# Seed with real data row and generate samples
synthetic_binary = rbm.generate(
	initial_data=data_tensor[:1],
	n_samples=100,
	k_thermalization=1000,
)

# Convert binary synthetic data back to real-valued space
synthetic_returns = processor.inverse_transform(synthetic_binary)
print(synthetic_returns.head())
```

### C) Run Linear Walk-Forward Backtest

```python
from RBM.backtest import run_linear_backtest

# df must include Date, Company, target, and feature columns
# sp500_constituents_df must include Date and Ticker
results = run_linear_backtest(
	df=df,
	sp500_constituents_df=sp500_constituents_df,
	y_var="RTN1M",
	train_months=6,
	test_months=1,
	embargo_months=1,
	blackout_months=1,
)
```

## Training Hyperparameters

An example momentum schedule is provided in:

- `RBM/# Training Hyperparameters.txt`

This includes a switch from initial to higher momentum after early epochs.

## Notes

- This repository is research-oriented; scripts are structured as reusable modules rather than a packaged CLI.
- Ensure your input data schema matches function expectations (`Date`, `Company`, return targets, numeric features).
- For reproducibility, set random seeds in NumPy/PyTorch and pin package versions.

## Future Improvements (Suggested)

- Add a `requirements.txt` and/or `pyproject.toml`
- Add dedicated training/evaluation entry scripts
- Add unit tests for preprocessing and backtest split logic
