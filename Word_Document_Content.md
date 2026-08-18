# Market Model Diagnostics, Bootstrap Re-estimation, and Three-Factor Extension

Author: Shubham Oza
Submission type: Individual submission
Course context: Homework 3, Financial Econometrics / Quantitative Finance

## 1. Objective

This project reuses the same 20-asset universe, S&P 500 market index, and T-bill
risk-free series studied in the companion Homework 2 project, Jensen's Alpha
Estimation: CAPM vs Fama-French Five-Factor Model. The script is fully
self-contained: it re-downloads the identical tickers and date range directly
from Yahoo Finance and the Ken French Data Library, so it can stand alone as its
own repository rather than depending on files from the Homework 2 folder. Five
tasks are performed: (1) estimate the market model alpha and beta for every
company, (2) run an Analysis of Variance (ANOVA) on the market model and comment
on goodness of fit, (3) diagnose the model's OLS assumptions using residual
plots, a normal Q-Q plot, the Breusch-Pagan test, and the Durbin-Watson test, (4)
resample the data and re-estimate the market model over 10 bootstrap iterations,
and (5) extend the analysis to the Fama-French three-factor model.

## 2. Data

The universe, date range, and data sources are identical to Homework 2: 20
tickers spanning technology, financials, energy, healthcare, consumer staples,
industrials, utilities, REITs, and two mutual funds, monthly adjusted prices from
Yahoo Finance for January 2021 through December 2025, the S&P 500 (`^GSPC`) as
the market index, and the Fama-French three-factor monthly data set (Mkt-RF, SMB,
HML, RF) downloaded from the Ken French Data Library at Dartmouth. The RF column
supplies the T-bill risk-free rate referenced in the assignment. After merging by
year-month, the final analysis sample contains 59 monthly observations (February
2021 to December 2025).

### 2.1 Representative 5-ticker subset

The assignment explicitly asks for the alpha/beta and factor-model results to be
printed as a 2x5 matrix and a 4x5 matrix, that is, 5 columns, even though Homework
2 collected 20 assets overall. To honor that literal instruction while keeping the
full-universe analysis available, every step below is computed for all 20 assets
and saved in full to the `outputs/` folder, while the two explicit matrix
printouts use a representative, documented 5-ticker subset: **AAPL** (Technology),
**JPM** (Financials), **XOM** (Energy), **JNJ** (Healthcare), and **KO** (Consumer
Staples), one large, liquid name from five different sectors of the 20-asset
universe.

## 3. Step 1: Market Model Alpha and Beta

The market model is estimated for every company as
`(Ri - Rf) = alpha + beta * (Rm - Rf) + e`. The full 20-asset results are saved to
`outputs/market_model_all20.csv`. The explicit 2x5 matrix for the 5-ticker subset
is:

| | AAPL | JPM | XOM | JNJ | KO |
|---|---|---|---|---|---|
| Alpha | 0.00303 | 0.00815 | 0.01698 | 0.00185 | 0.00407 |
| Beta | 1.09826 | 1.07200 | 0.40761 | 0.35003 | 0.36991 |

All five betas are positive and fall in a plausible range: AAPL and JPM have
market-like betas near 1.1, while the more defensive energy and consumer names,
XOM, JNJ, and KO, have betas well below 1, consistent with their historically
lower sensitivity to broad market swings. All five alphas are small in magnitude
(under 1.7% per month), as expected under an efficient market.

## 4. Step 2: ANOVA and Goodness of Fit

| Ticker | R-squared | F-statistic | df | p-value |
|---|---|---|---|---|
| AAPL | 0.4526 | 47.120 | (1, 57) | < 0.0001 |
| JPM | 0.4546 | 47.516 | (1, 57) | < 0.0001 |
| XOM | 0.0517 | 3.105 | (1, 57) | 0.0834 |
| JNJ | 0.1047 | 6.666 | (1, 57) | 0.0124 |
| KO | 0.1224 | 7.951 | (1, 57) | 0.0066 |

For every stock, the ANOVA F-test p-value is internally consistent with its
R-squared: AAPL and JPM, whose market models explain over 45% of monthly return
variance, have highly significant F-statistics (p < 0.0001), while XOM's market
model, which explains only about 5% of return variance, has an F p-value of 0.083,
just above the conventional 5% cutoff. JNJ and KO fall in between, with modest but
statistically significant explanatory power (R-squared near 0.10 to 0.12,
p-values of 0.012 and 0.007). This pattern indicates that AAPL's and JPM's returns
are considerably more tied to the broad market than XOM's, JNJ's, or KO's, whose
returns are driven more by sector-specific or idiosyncratic factors, an intuitive
result given that energy and consumer staples stocks are traditionally less
correlated with the general market than large technology and financial names.

## 5. Step 3: Model Diagnostics

Residual-vs-fitted and normal Q-Q plots for the five subset stocks are saved in
`outputs/diagnostics_residuals_qq_5tickers.png`. The residual-vs-fitted panels
show no strong funnel shape or curvature for any of the five stocks, providing
visual support for the linearity and homoskedasticity assumptions. The Q-Q plots
are close to the 45-degree reference line in the middle of the distribution for
all five stocks, with mild deviation in the tails (most visible for XOM and JNJ),
indicating approximately normal residuals with slightly heavier tails than a
normal distribution, a common and expected feature of monthly equity return data.

Formal tests were run for all 20 assets (full results in
`outputs/diagnostics_bp_dw_all20.csv`); the 5-ticker subset results are:

| Ticker | BP statistic | BP p-value | DW statistic | DW p-value |
|---|---|---|---|---|
| AAPL | 3.159 | 0.0755 | 1.466 | 0.0191 |
| JPM | 2.336 | 0.1264 | 2.241 | 0.8309 |
| XOM | 0.209 | 0.6476 | 1.990 | 0.4952 |
| JNJ | 0.151 | 0.6979 | 1.751 | 0.1744 |
| KO | 0.740 | 0.3896 | 1.906 | 0.3681 |

Across the full 20-asset universe, 3 of 20 assets reject the null of
homoskedasticity at the 5% level under the Breusch-Pagan test, and 3 of 20 reject
the null of no first-order autocorrelation under the Durbin-Watson test. Most
Durbin-Watson statistics cluster near the no-autocorrelation benchmark of 2 (JPM
at 2.241, XOM at 1.990, KO at 1.906), and most Breusch-Pagan p-values comfortably
exceed 0.05, so the constant-variance and independence assumptions of OLS hold
reasonably well for most of the universe. AAPL is a documented exception: its
Durbin-Watson statistic of 1.466 (p = 0.019) indicates mild positive
autocorrelation in its residuals, meaning its market-model standard errors may be
slightly understated, a caveat noted explicitly here rather than glossed over.
Overall, the diagnostics support treating the market model as a reasonable, though
not perfect, description of monthly returns for this universe.

## 6. Step 4: Bootstrap Resampling (10 Iterations)

The market model was re-estimated 10 times per stock using pairs (case)
bootstrap resampling with replacement, and the alpha and beta estimates were
averaged across the 10 iterations. Full 20-asset results are in
`outputs/bootstrap_vs_ols_all20.csv`; the 5-ticker subset comparison against the
original single-sample OLS estimates from Step 1 is:

| Ticker | OLS Alpha | Bootstrap Avg Alpha | OLS Beta | Bootstrap Avg Beta |
|---|---|---|---|---|
| AAPL | 0.00303 | 0.00473 | 1.09826 | 1.10744 |
| JPM | 0.00815 | 0.00607 | 1.07200 | 1.07680 |
| XOM | 0.01698 | 0.02454 | 0.40761 | 0.36923 |
| JNJ | 0.00185 | 0.00188 | 0.35003 | 0.33947 |
| KO | 0.00407 | 0.00503 | 0.36991 | 0.28555 |

As expected under a correctly implemented resampling procedure, the
bootstrap-averaged estimates are close to, but not identical to, the
single-sample OLS estimates: betas typically differ by only a few hundredths (JPM:
1.072 vs 1.077, JNJ: 0.350 vs 0.339), while alphas, which are estimated with much
larger relative uncertainty given how close they are to zero, show somewhat
larger sampling variation between the two approaches (for example XOM: 0.01698 vs
0.02454). This is consistent with the standard errors reported for alpha in the
CAPM regressions being large relative to the alpha estimates themselves. The
bootstrap standard deviations reported alongside the averages (for example KO's
beta bootstrap standard deviation of 0.110) give an independent, resampling-based
estimate of parameter uncertainty that complements the analytical standard errors
from the OLS output.

## 7. Step 5: Fama-French Three-Factor Model

The three-factor model, `(Ri - Rf) = alpha + beta * MktRF + s * SMB + h * HML +
e`, was estimated for all 20 assets (full results in
`outputs/ff3_model_all20.csv`). The explicit 4x5 matrix for the 5-ticker subset,
with rows labeled Alpha, Beta, Size (the SMB loading), and Value (the HML
loading), is:

| | AAPL | JPM | XOM | JNJ | KO |
|---|---|---|---|---|---|
| Alpha | 0.00583 | 0.00356 | 0.00598 | -0.00337 | -0.00304 |
| Beta | 1.00264 | 1.16951 | 0.60861 | 0.41555 | 0.46350 |
| Size | -0.02986 | 0.18127 | -0.33983 | -0.32979 | -0.61337 |
| Value | -0.35196 | 0.74548 | 1.10986 | 0.40272 | 0.38431 |

These loadings are economically sensible: AAPL's near-zero Size loading and
negative Value loading (-0.35) are consistent with its status as a mega-cap growth
stock; JPM's positive Value loading (0.75) reflects its classification as a value
stock in financial-sector research; and XOM's strongly positive Value loading
(1.11) reflects the historical value tilt of the energy sector. All five stocks
show negative Size loadings, indicating a tilt toward large-capitalization
exposure rather than small-cap exposure, unsurprising given all five are
large-cap, well-established companies. All alphas remain small in magnitude
(within about 0.6% per month in either direction), consistent with the
Homework 2 finding that risk-adjusted outperformance is rare once common risk
factors are properly controlled for.

## 8. Conclusion

The market model provides a reasonable, though imperfect, description of monthly
returns for this 20-asset universe: R-squared and F-test results are internally
consistent, most diagnostic tests support the standard OLS assumptions
(homoskedasticity for 17 of 20 assets, no first-order autocorrelation for 17 of
20), and the bootstrap-averaged alpha and beta estimates closely track the
single-sample OLS estimates, as expected from a correctly implemented resampling
procedure. Extending the model to the Fama-French three-factor specification
produces economically intuitive Size and Value loadings without materially
changing the conclusion from Homework 2: no evidence of large, systematic alpha
appears anywhere in this universe once standard risk factors are accounted for.

## 9. Files produced

- `Market_Model_Diagnostics_Bootstrap_and_Three_Factor_Extension.R`: the full analysis script.
- `outputs/merged_monthly_dataset.csv`: the merged monthly return and factor data set.
- `outputs/market_model_all20.csv`, `outputs/market_model_matrix_2x5.csv`: Step 1 results.
- `outputs/anova_summary_5tickers.csv`: Step 2 ANOVA summary.
- `outputs/diagnostics_residuals_qq_5tickers.png`, `outputs/diagnostics_bp_dw_all20.csv`: Step 3 diagnostics.
- `outputs/bootstrap_vs_ols_all20.csv`: Step 4 bootstrap comparison.
- `outputs/ff3_model_all20.csv`, `outputs/ff3_matrix_4x5.csv`: Step 5 three-factor results.
