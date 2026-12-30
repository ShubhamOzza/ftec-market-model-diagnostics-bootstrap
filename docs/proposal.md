# Proposal: does the market model hold up for 20 diversified assets?

Written on 2026-12-30, before I ran any of the extension below. The homework was done and graded earlier in 2026, and
my first R version of it (August 2026) is in `original_r/`.

## The assignment

Homework 3 of Finance with R (UT Dallas MS FinTech, Spring 2026) reuses the Homework 2 data: stock prices, the S&P 500
and the T-bill rate. It asks for five steps:

1. a market model for each stock, with alpha and beta printed as a labelled 2x5 matrix;
2. an ANOVA and a comment on goodness of fit;
3. model diagnostics: residual plots, a normal plot, the Breusch-Pagan and Durbin-Watson tests, and a comment on
   whether the assumptions hold;
4. resampling: refit the market model on resampled data 10 times and average the alphas and betas;
5. the Fama-French three-factor model for each stock, with the coefficients printed as a labelled 4x5 matrix
   (Alpha, Beta, Size, Value).

The course's lecture on classical linear regression model (CLRM) specification lists more tests than the brief: White's
test for heteroskedasticity, Breusch-Godfrey for higher-order autocorrelation, Bera-Jarque for normality, Ramsey's
RESET for functional form, and the Chow test for parameter stability, with White and Newey-West standard errors as
remedies. I will use them.

## What my first version did and what I will change

The R version used the Homework 2 universe of 20 assets, printed the two matrices for five of them (AAPL, JPM, XOM,
JNJ, KO), and ran every step for all 20. It used the S&P 500 price index as the market. Breusch-Pagan rejected for 3
of 20 assets and Durbin-Watson for 3 of 20, and the 10-iteration bootstrap averages were close to OLS.

Changes on purpose:

* the S&P 500 total-return index as the market, because the Homework 2 rebuild showed that the price index puts the
  dividend yield into alpha;
* 60 months instead of 59;
* the counts of test rejections compared with luck: 20 tests at 5% reject about once by chance;
* the 10-iteration bootstrap run as asked, then repeated to show how much a 10-iteration average moves from run to
  run, and a 2,000-iteration bootstrap for standard errors and intervals;
* the lecture's extra tests and remedies, and a Chow test of whether alpha and beta are the same in 2016-2020 and
  2021-2025.

## The claims

They are in `config.yaml` under `claims`, each with a pass mark and a note on whether the R run had already shown me
the answer. Two had (c1 Breusch-Pagan, c8 three-factor fit). The other six are blind. My predictions: the
heteroskedasticity, autocorrelation and functional-form counts are no more than luck (c1 to c4), bootstrap standard
errors are close to OLS ones (c5), betas change between the two periods (c6), and they move toward one (c7), as Blume
(1971) found for NYSE stocks.

Pseudo code of the core steps:

```
for each asset i:
    fit  r_i - rf = a_i + b_i (r_m - rf) + e_i
    ANOVA: F = MSR / MSE, R2 = SSR / SST
    diagnostics on e_i: BP, White, DW (exact p by simulation), BG(12), JB, RESET
    homework bootstrap: 10 times, draw 60 months with replacement, refit, average a and b
    full bootstrap: 2,000 draws, standard error and 95% percentile interval of b
    Chow: fit on 2016-2020 and 2021-2025 separately and pooled; F test of equal (a, b)
count rejections per test; binomial test of each count with p0 = 0.05
regress b(2021-2025) on b(2016-2020) across the 20 assets
```

## Problems I expect

* Sixty months is short for a test of 12 autocorrelation lags; Breusch-Godfrey will have low power.
* statsmodels has no exact Durbin-Watson p-value, so I will simulate the statistic's distribution with the regressors
  fixed and normal errors, which is the exact test's own assumption.
* The 2020 crash sits inside the earlier period and will dominate any test of beta stability. I will report it rather
  than drop months.
* There is no prediction, so the machine learning life cycle mostly does not apply. The earlier period is the closest
  thing to an out-of-sample check.

## References

* Blume, M. E. (1971). On the assessment of risk. Journal of Finance 26(1), 1-10.
* Fama, E. F. and French, K. R. (1993). Common risk factors in the returns on stocks and bonds. Journal of Financial Economics 33(1), 3-56.
* Ramsey, J. B. (1969). Tests for specification errors in classical linear least-squares regression analysis. Journal of the Royal Statistical Society B 31(2), 350-371.
