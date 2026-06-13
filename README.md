# Entropy in the Stock Market

This repository contains my undergraduate thesis work on using entropy to study the Indian stock market.

The project focuses mainly on Indian IT stocks and looks at whether entropy can help identify market regimes, coordinated behaviour and recovery after shocks.

## Main Questions

The project studies:

- How rolling entropy changes over time
- Whether low-entropy periods occur across several stocks together
- Whether these joint events are statistically significant
- How results change with different rolling windows and thresholds
- How quickly entropy returns to normal after a shock

## Stocks Used

The dataset includes companies such as:

- Infosys
- Wipro
- HCL Technologies
- TCS
- Tech Mahindra
- Mphasis
- Coforge
- Zensar
- Cyient
- Tata Elxsi

The NIFTY IT index is also included.

## Repository Structure

```text
Codes/
Codes for graphs/
Datasets/
```

The main scripts are:

- `Data collection.py`
- `Data Processing.py`
- `Entropy Calculation.py`
- `Relaxation Analysis.py`

The `Codes for graphs` folder contains revised versions used for cleaner final plots.

## Method

The workflow is:

1. Download historical stock prices using `yfinance`
2. Clean and align the data
3. Convert price movement into a symbolic sequence
4. Calculate rolling Shannon entropy
5. Mark unusually low-entropy periods
6. Count how many stocks show low entropy on the same day
7. Compare the result with a Poisson-binomial null model
8. Study how entropy relaxes after identified events

For a binary sequence, the entropy is:

```text
H = -p log2(p) - (1-p) log2(1-p)
```

## Running the Code

Because some filenames contain spaces, use quotation marks.

```bash
python "Codes/Data collection.py"
python "Codes/Data Processing.py"
python "Codes/Entropy Calculation.py"
python "Codes/Relaxation Analysis.py"
```

## Outputs

The code creates plots and CSV files for:

- Rolling entropy
- Coordinated low-entropy events
- Sensitivity tests
- Event thresholds
- Relaxation analysis

## Note

The results depend on the rolling window, threshold, date range and symbolisation method.

This is an academic research project and not a trading strategy or financial recommendation.
