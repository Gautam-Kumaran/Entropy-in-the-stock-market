# Entropy-Based Analysis of Indian IT Stocks

This repository contains the code and results from my undergraduate thesis:

**Entropy-Based Analysis of Coordination and Relaxation in Indian IT Sector Stocks**

The project studies whether periods of low directional uncertainty occur together across stocks, and how stocks recover after entering these low-entropy states.

## Main Idea

Daily stock returns are converted into a binary sequence:

- `1` for a positive return
- `0` for a zero or negative return

Rolling Shannon entropy is then calculated from the proportion of upward and downward movements.

```text
H = -p log2(p) - (1-p) log2(1-p)
```

High entropy represents a more balanced and uncertain sequence of price directions. Low entropy represents a period of stronger directional persistence.

## Dataset

The analysis uses fourteen Indian IT stocks:

- INFY
- WIPRO
- HCLTECH
- TCS
- TECHM
- MPHASIS
- COFORGE
- ZENSAR
- CYIENT
- SONATA
- BIRLASOFT
- OFSS
- TATAELXSI
- RAMCOSYS

The NIFTY IT index is used as a sector-level reference.

The common analysis period begins on 28 August 2006 and extends to the latest available data.

## Analysis

The project has two main parts.

### Coordination

A stock is considered to be in a low-entropy state when its entropy falls below a stock-specific threshold:

```text
threshold = mean entropy - Z × standard deviation
```

The number of stocks in low-entropy states at the same time is compared with a Poisson-binomial null model. This allows each stock to have its own baseline probability of entering a low-entropy state.

The baseline parameters are:

```text
Rolling window W = 45 days
Threshold Z = 1.75
Significance level = 0.01
```

For these settings, at least four stocks must be in a low-entropy state at the same time for the event to be considered statistically significant.

### Relaxation

For every low-entropy episode, two recovery times are measured:

- **Threshold recovery:** time taken for entropy to rise above the low-entropy threshold
- **Mean recovery:** time taken for entropy to return to its historical mean

The analysis also checks whether recovery depends on:

- The depth of the entropy drop
- The price movement during the event
- The number of other stocks in low-entropy states
- Whether the NIFTY IT index was also in a low-entropy state

## Main Results

Low-entropy states occur across multiple stocks more often than expected under independence.

Using the baseline parameters:

- The significant coordination threshold is `K = 4`
- 111 coordinated events were identified
- Coordinated behaviour remained present across different window sizes and threshold choices

The recovery process showed two different timescales:

- Average threshold recovery: about **6.2 trading days**
- Average mean recovery: about **25.7 trading days**

The depth of the entropy drop was strongly related to threshold recovery, with a correlation of about `r = 0.76`.

The relationship was much weaker for recovery to the mean, with a correlation of about `r = 0.26`.

This suggests that the early stage of recovery is influenced by the initial strength of the low-entropy event, while the later return to normal behaviour is more stochastic.

Coordination across stocks and the state of the NIFTY IT index did not have a significant effect on recovery time.

## Repository Structure

```text
Data collection_revised.py
Data Processing_revised.py
Entropy_Calculation_revised.py
Relaxation Analysis_revised.py
sanity check_revised.py
Datasets/
final_thesis_pack/
```

### `Data collection_revised.py`

Downloads the full available price history for the selected stocks and the NIFTY IT index using `yfinance`.

### `Data Processing_revised.py`

Cleans the price data, calculates log returns, removes extreme outliers and creates the binary return sequence.

### `Entropy_Calculation_revised.py`

Calculates rolling entropy, identifies low-entropy states, runs the Poisson-binomial coordination test and performs the parameter sensitivity analysis.

### `Relaxation Analysis_revised.py`

Detects low-entropy episodes, calculates recovery times and tests their relationship with event strength, coordination and sector conditions.

### `sanity check_revised.py`

Checks the final episode-level dataset, missing values, correlations and conditioning results.

## Outputs

The scripts save their results inside:

```text
final_thesis_pack/
```

This includes:

- Coordination plots
- Parameter sensitivity heatmaps
- Raw entropy time series
- Episode-level recovery data
- Recovery-time distributions
- Correlation tables
- Final thesis figures and summary tables

## Limitations

The binary representation keeps only the direction of returns and ignores their magnitude.

The entropy measure also depends only on the proportion of upward and downward movements inside each window, not their exact order.

The study is limited to one sector and is observational, so the results show statistical relationships rather than causal effects.

## Thesis

The full thesis is included in the repository for a complete explanation of the method, results and conclusions.

This project is academic research and is not intended to be used as a trading strategy.
