# Market Model Diagnostics, Bootstrap Re-estimation, and Three-Factor Extension

Author: Shubham Oza (individual submission)

## What this project does

Reuses the same 20-asset universe, S&P 500 index, and T-bill risk-free series
studied in the companion project, Jensen's Alpha Estimation: CAPM vs
Fama-French Five-Factor Model, but re-downloads all data independently so this
folder is fully self-contained. Estimates the market model alpha and beta for
every company, runs an ANOVA and formal residual diagnostics (Breusch-Pagan and
Durbin-Watson tests), re-estimates the model with 10-iteration bootstrap
resampling, and extends the analysis to the Fama-French three-factor model.
Explicit 2x5 (alpha, beta) and 4x5 (alpha, beta, size, value) matrices are
printed for a representative 5-ticker subset, as literally requested by the
assignment, while full 20-asset results are computed and saved for every step.

## Requirements

- R (tested on R 4.6.1)
- Packages: `quantmod`, `xts`, `zoo`, `TTR`, `lmtest` (all available on CRAN; on
  this machine they are already installed under the user library and loaded via
  `~/.Renviron`)
- Working internet access (the script downloads live data from Yahoo Finance and
  the Ken French Data Library on every run; it does not use any cached or
  hard-coded data, and does not read from the Homework 2 folder)

## How to run

From a terminal with R's `bin` directory on the PATH, for example:

```bash
export PATH="$PATH:/c/Program Files/R/R-4.6.1/bin"
cd "Market_Model_Diagnostics_Bootstrap_and_Three_Factor_Extension"
Rscript "Market_Model_Diagnostics_Bootstrap_and_Three_Factor_Extension.R"
```

On Windows PowerShell:

```powershell
$env:PATH += ";C:\Program Files\R\R-4.6.1\bin"
Rscript "Market_Model_Diagnostics_Bootstrap_and_Three_Factor_Extension.R"
```

The script prints all matrices and tables to the console as it runs and writes
every table and chart to the `outputs/` subfolder. A full run takes about 30 to
60 seconds, depending on network speed.

## Project structure

```
Market_Model_Diagnostics_Bootstrap_and_Three_Factor_Extension/
  Market_Model_Diagnostics_Bootstrap_and_Three_Factor_Extension.R   analysis script
  Word_Document_Content.md                                          full written report
  LinkedIn_Project_Portfolio_Entry.md                                portfolio summary
  README.md                                                          this file
  outputs/                                                           generated CSVs and PNG charts
```

## Note on the 5-ticker subset

The assignment explicitly requests a 2x5 matrix (rows: Alpha, Beta) and a 4x5
matrix (rows: Alpha, Beta, Size, Value), that is, 5 columns, even though the
underlying universe has 20 assets. The representative subset used for these two
printouts is AAPL (Technology), JPM (Financials), XOM (Energy), JNJ (Healthcare),
and KO (Consumer Staples), one liquid large-cap name from five different sectors.
Steps 1 through 5 are still computed for all 20 assets; the full tables are saved
to `outputs/market_model_all20.csv`, `outputs/bootstrap_vs_ols_all20.csv`,
`outputs/diagnostics_bp_dw_all20.csv`, and `outputs/ff3_model_all20.csv`.

## Results summary

- Step 1 (market model): betas for the 5-ticker subset range from 0.35 (JNJ) to
  1.10 (AAPL), all economically plausible; alphas are all small (under 1.7% per
  month).
- Step 2 (ANOVA): F-test p-values are internally consistent with each stock's
  R-squared; AAPL and JPM (R-squared about 0.45) are highly significant
  (p < 0.0001), while XOM (R-squared about 0.05) is borderline (p = 0.083).
- Step 3 (diagnostics): across all 20 assets, 3 reject homoskedasticity
  (Breusch-Pagan, p < 0.05) and 3 reject no-autocorrelation (Durbin-Watson,
  p < 0.05); the majority of the universe supports standard OLS assumptions.
  AAPL shows mild positive autocorrelation (Durbin-Watson = 1.47, p = 0.019),
  noted as an exception.
- Step 4 (bootstrap): 10-iteration bootstrap-averaged alpha and beta estimates
  closely track the single-sample OLS estimates for all 5 subset tickers (for
  example JPM beta: 1.072 OLS vs 1.077 bootstrap average), as expected under a
  correctly implemented resampling procedure.
- Step 5 (Fama-French 3-factor): Size and Value loadings are economically
  intuitive, for example JPM's positive Value loading (0.75, consistent with its
  classification as a financial value stock) and AAPL's near-zero Size loading
  with a negative Value tilt (-0.35, consistent with its mega-cap growth
  profile).

## Data sources

- Stock and index prices: Yahoo Finance, via `quantmod::getSymbols()`.
- Fama-French three factors (Mkt-RF, SMB, HML) and the risk-free rate (RF, the
  one-month T-bill rate): Ken French Data Library, Dartmouth
  (`https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html`),
  downloaded programmatically as a zip file and parsed directly by the script.
