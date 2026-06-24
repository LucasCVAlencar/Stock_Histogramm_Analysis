# Asset Histogram Analysis

A small package to analyze historical daily stock returns, plot return histograms, and fit a Gaussian mixture model (GMM) to the return distribution.

## Install

```bash
cd stock_histogramm_analysis
python -m pip install -e .
```

## Requirements

- Python 3.10+
- `numpy`
- `pandas`
- `matplotlib`
- `yfinance`

These dependencies are already declared in `pyproject.toml`.

## Run

```bash
python batch_analysis.py
```

This script will:

- download historical daily `Open` and `Close` prices for a predefined list of tickers
- compute daily returns
- plot the return time series and histogram
- fit a Gaussian mixture model to the returns with EM
- print the selected component count and fit parameters

## Files

- `batch_analysis.py` — main runner for batch ticker analysis
- `historical_data.py` — data loading, histogram plotting, and GMM fitting
- `pyproject.toml` — package metadata and dependencies
- `README.md` — project documentation

## Customize

Change the tickers or `start_date` in `batch_analysis.py` to analyze other assets or windows.
