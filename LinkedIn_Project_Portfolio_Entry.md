# LinkedIn Project Portfolio Entry

## Title

Market Model Diagnostics, Bootstrap Re-estimation, and Three-Factor Extension

## Description

Built a self-contained R pipeline that stress-tests the market model (CAPM) on a
20-asset universe spanning technology, financials, energy, healthcare, consumer
staples, industrials, utilities, REITs, and mutual funds. The project estimates
each company's alpha and beta, runs an Analysis of Variance to evaluate goodness
of fit, and formally diagnoses the model's OLS assumptions using residual plots,
a normal Q-Q plot, the Breusch-Pagan test for heteroskedasticity, and the
Durbin-Watson test for autocorrelation. It then validates the single-sample OLS
estimates against a 10-iteration pairs-bootstrap resampling procedure, and
finally extends the analysis to the Fama-French three-factor model, printing
labeled alpha/beta and size/value factor-loading matrices for a representative
5-stock subset (Apple, JPMorgan, ExxonMobil, Johnson & Johnson, and Coca-Cola).

Key finding: the market model's OLS assumptions hold reasonably well across most
of the universe (homoskedasticity and no autocorrelation both supported for 17 of
20 assets at the 5% level), the bootstrap-averaged estimates closely track the
original OLS estimates as theory predicts, and the three-factor model produces
economically intuitive size and value tilts without uncovering hidden alpha,
reinforcing the market-efficiency conclusion from the companion Jensen's alpha
project.

## Skills

R programming, market model / CAPM estimation, Analysis of Variance (ANOVA),
regression diagnostics, Breusch-Pagan test, Durbin-Watson test, bootstrap
resampling, Fama-French three-factor model, time-series econometrics, data
visualization, financial data engineering, Yahoo Finance API (quantmod), Ken
French data library integration.

## Media recommendations

- `outputs/diagnostics_residuals_qq_5tickers.png`: a compact, professional 10-panel diagnostic grid that demonstrates rigorous regression practice.
- A screenshot of the printed 2x5 and 4x5 labeled console matrices, which show the deliverable's exact format as requested by the assignment.
- `outputs/bootstrap_vs_ols_all20.csv` rendered as a small table graphic, showing OLS versus bootstrap-averaged estimates side by side.
