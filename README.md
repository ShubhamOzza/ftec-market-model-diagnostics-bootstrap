# Does the market model hold up for 20 diversified assets?

Homework 3 of Finance with R (UT Dallas MS FinTech, Spring 2026) asks for a market model per stock, an ANOVA, the
model diagnostics, a 10-iteration bootstrap and the Fama-French three-factor model. I rebuilt my first R version in
Python with the data downloaded by code. Then I ran every test in the course's lecture on the classical linear
regression model, checked the counts of rejections against luck, and tested whether beta stayed the same between
2016-2020 and 2021-2025.

Full write-up with every table and chart: [`notebooks/Market_Model_Diagnostics.ipynb`](notebooks/Market_Model_Diagnostics.ipynb)
(project page: [shubhamozza.github.io/ftec-market-model-diagnostics-bootstrap](https://shubhamozza.github.io/ftec-market-model-diagnostics-bootstrap/)).

## The story in one minute

1. I took the 20 assets from Homework 2 (18 stocks from 10 sectors, an S&P 500 index fund and an active fund) and
   60 months of returns, 2021-01 to
   2025-12, and regressed each one's excess return on the market's.
2. Betas run from 0.33 (VZ) to
   1.42 (PLD), and the market explains a median
   36% of an asset's monthly variance.
3. Six tests check the model's assumptions. With 20 assets at 5%, each test rejects for about one asset by luck.
   Heteroskedasticity, autocorrelation and functional form come in at or near that rate. Normality does not:
   Jarque-Bera rejects for 6 of 20.
4. Robust standard errors change no verdict, and a 2,000-draw bootstrap gives the same standard errors as OLS. The
   brief's 10-iteration average carries noise of its own (about 0.05 in beta),
   so it cannot check OLS.
5. Beta is the weak point. The Chow test finds a change between 2016-2020 and 2021-2025 for
   4 assets, against 1 by luck, and across assets the slope of new beta on old beta is
   0.48: betas drift toward one, as Blume (1971) found.

In plain terms: the market model is a fair description of these assets over five years, except that its residuals
have fat tails and a stock's beta does not stay put from one five years to the next.

## What I changed from my first R version

| | First R version (`original_r/`) | This version | Why |
|---|---|---|---|
| Market | `^GSPC`, price only | `^SP500TR` | asset prices include dividends, so the market must too |
| Months | 59 | 60 | the first version lost January 2021 |
| Diagnostics | Breusch-Pagan, Durbin-Watson | also White, Breusch-Godfrey, Jarque-Bera, RESET | the lecture's list |
| Reading the counts | as they are | binomial test against the 5% luck rate | 20 tests at 5% reject about once with no violation |
| Bootstrap | 10 iterations | 10 as asked, 2,000, and the spread of the 10-iteration average | 10 draws cannot give a reliable standard error |
| Remedies | none | White (HC3) and Newey-West standard errors | the lecture's fixes |
| Stability | none | Chow test, Blume regression | the lecture's parameter-stability test |
| Cross-check | none | my Python on the first version's own data matches its numbers to 5e-06 | the same regressions in both languages |

## Results

The brief's 2x5 matrix (market model, 2021-2025):

|  | AAPL | JPM | XOM | JNJ | KO |
|---|---|---|---|---|---|
| Alpha | 0.00176 | 0.00727 | 0.01788 | 0.00214 | 0.00138 |
| Beta | 1.0951 | 1.0666 | 0.3914 | 0.3420 | 0.3902 |

ANOVA for the same five stocks:

| Ticker | SS model | SS residual | df | F | p-value | R2 |
|---|---|---|---|---|---|---|
| AAPL | 0.1333 | 0.1615 | 1, 58 | 47.9 | 4e-09 | 0.45 |
| JPM | 0.1265 | 0.1528 | 1, 58 | 48.0 | 3.9e-09 | 0.45 |
| XOM | 0.0170 | 0.3428 | 1, 58 | 2.9 | 0.095 | 0.05 |
| JNJ | 0.0130 | 0.1173 | 1, 58 | 6.4 | 0.014 | 0.10 |
| KO | 0.0169 | 0.1230 | 1, 58 | 8.0 | 0.0065 | 0.12 |

The diagnostic tests on all 20 assets. A binomial p below 0.05 means more rejections than luck:

| Test | What it checks | Rejections at 5% | Assets | Expected by luck | Binomial p |
|---|---|---|---|---|---|
| Breusch-Pagan | constant variance (linear in the market) | 3 | MSFT, AMZN, O | 1 | 0.08 |
| White | constant variance (any form) | 2 | AMZN, O | 1 | 0.26 |
| Durbin-Watson | no first-order autocorrelation | 2 | AAPL, O | 1 | 0.26 |
| Breusch-Godfrey (12) | no autocorrelation up to 12 lags | 0 | none | 1 | 1.00 |
| Jarque-Bera | normal residuals | 6 | BAC, XOM, UNH, HON, PLD, VFIAX | 1 | 0.00 |
| RESET | linear functional form | 2 | GOOGL, HON | 1 | 0.26 |

![Diagnostic p-values](figures/fig2_diagnostic_pvalues.png)

The brief's bootstrap. The third column shows where 95% of other 10-iteration runs would land:

| Ticker | OLS beta | 10-iteration average | 95% of 10-iteration averages | Bootstrap s.e. | OLS s.e. | 95% bootstrap interval |
|---|---|---|---|---|---|---|
| AAPL | 1.095 | 1.108 | 1.005 to 1.172 | 0.136 | 0.158 | 0.80 to 1.33 |
| JPM | 1.067 | 1.002 | 0.973 to 1.151 | 0.148 | 0.154 | 0.77 to 1.35 |
| XOM | 0.391 | 0.394 | 0.214 to 0.551 | 0.260 | 0.231 | -0.13 to 0.90 |
| JNJ | 0.342 | 0.367 | 0.273 to 0.434 | 0.127 | 0.135 | 0.12 to 0.61 |
| KO | 0.390 | 0.415 | 0.309 to 0.476 | 0.132 | 0.138 | 0.14 to 0.66 |

![Bootstrap distribution of beta](figures/fig3_bootstrap_beta.png)

The brief's 4x5 matrix (Fama-French three-factor model):

|  | AAPL | JPM | XOM | JNJ | KO |
|---|---|---|---|---|---|
| Alpha | 0.0060 | 0.0028 | 0.0076 | -0.0019 | -0.0053 |
| Beta | 0.9986 | 1.1731 | 0.5781 | 0.3913 | 0.4844 |
| Size | -0.0136 | 0.1404 | -0.2372 | -0.2341 | -0.7618 |
| Value | -0.3531 | 0.7486 | 1.1215 | 0.4045 | 0.3664 |

![Three-factor loadings](figures/fig5_ff3_loadings.png)

Beta in 2016-2020 against beta in 2021-2025. Points on the dashed line kept their beta:

![Beta stability](figures/fig4_beta_stability.png)

The Chow test rejects for XOM, CVX,
NEE and PLD (binomial p =
0.016). Leaving the 2020 crash months out, a check I added after seeing the
results, gives 6 rejections instead.

## Claims written down before the extension ran

Each claim was committed in `config.yaml` before the extension ran. The "Blind?" column says whether my first version
had already shown me the answer. 8 of 8 hold, 6 of
the 6 blind ones.

| Claim | Blind? | Result | Holds? |
|---|---|---|---|
| the number of Breusch-Pagan rejections at 5% across 20 assets is no more than luck allows | no (seen in the R run) | 3 of 20, p = 0.08 | yes |
| the number of White-test rejections at 5% is no more than luck allows | yes | 2 of 20, p = 0.26 | yes |
| the number of Breusch-Godfrey (12 lags) rejections at 5% is no more than luck allows | yes | 0 of 20, p = 1.00 | yes |
| the number of RESET rejections at 5% is no more than luck allows | yes | 2 of 20, p = 0.26 | yes |
| the median ratio of the bootstrap standard error of beta to the OLS one lies in the band | yes | median ratio 1.01 | yes |
| the Chow test rejects equal alpha and beta in 2016-2020 and 2021-2025 for more assets than luck allows | yes | 4 of 20, p = 0.016 | yes |
| regressing 2021-2025 betas on 2016-2020 betas gives a slope between 0 and 1 (Blume, 1971) | yes | slope 0.48 | yes |
| the median adjusted R-squared is higher under the three-factor model than under the market model | no (seen in the R run) | median adjusted R2 0.41 against 0.35 | yes |

## Splits

There is no model to train, so there is no training and test split. 2021-2025 is the homework's sample. 2016-2020 is
used only for the stability tests, as the second period.

## What is in this repo

| Path | What it is |
|---|---|
| `notebooks/Market_Model_Diagnostics.ipynb` | the write-up, executed, every regression and test run live |
| `src/mmdiag/` | data download and panel, regressions, diagnostics, bootstraps, Chow test, figures, `run_all` |
| `config.yaml` | universe, periods, test settings, seeds, pre-registered claims, the post-hoc check |
| `reports/results.json` | every number in this README, the notebook and the project page |
| `reports/*.csv` | per-asset results for every step |
| `figures/` | the five figures (copied to `docs/figures/`) |
| `original_r/` | my first R version, its outputs and its report, unchanged |
| `docs/proposal.md`, `HISTORY.md` | the plan written before the extension, and the research log |
| `tools/` | renders this README and the docs page from results, writes the notebook and the portfolio card |
| `tests/` | closed forms, test calibration, the R cross-check, results checks, document sync |

## Reproducing it

```bash
pip install -r requirements.txt
cd src && python -m mmdiag.run_all     # downloads into data/ on the first run, a few seconds after that
cd .. && python tools/render.py && python tools/make_notebook.py
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/Market_Model_Diagnostics.ipynb
python -m pytest -q
```

Prices come from Yahoo Finance and the factors from Ken French's data library. Both are downloaded by code into
`data/`, which is not committed. The run used prices retrieved 2026-12-30T12:31:29+00:00 and French's
file with the note "This file was created using the 202610 CRSP database." A later download can differ slightly, because French revises
past factor returns and Yahoo adjusts past prices for new dividends. The seeds are in `config.yaml`, so the rest
repeats exactly.

## Method and limits

* OLS of monthly excess returns on the market's, one regression per asset. Breusch-Pagan in Koenker's form, White,
  Durbin-Watson with the p-value simulated with the regressors fixed, Breusch-Godfrey with
  12 lags, Jarque-Bera, and RESET with squared and cubed fitted values.
* Sixty months per period: Jarque-Bera and Breusch-Godfrey have little power.
* The binomial luck test treats the 20 assets as independent. Their returns are correlated, so its p-values are too
  small.
* The 20 assets were picked by hand in Homework 2.
* The machine learning life cycle mostly does not apply (no prediction, tuning or deployment). What does apply is in
  the notebook: a data profile, a cross-check against the first version, the luck baseline and a second period.

## References

* Blume, M. E. (1971). On the assessment of risk. Journal of Finance 26(1), 1-10.
* Breusch, T. S. and Pagan, A. R. (1979). A simple test for heteroscedasticity and random coefficient variation. Econometrica 47(5), 1287-1294.
* Chow, G. C. (1960). Tests of equality between sets of coefficients in two linear regressions. Econometrica 28(3), 591-605.
* Fama, E. F. and French, K. R. (1993). Common risk factors in the returns on stocks and bonds. Journal of Financial Economics 33(1), 3-56.
* Jarque, C. M. and Bera, A. K. (1987). A test for normality of observations and regression residuals. International Statistical Review 55(2), 163-172.
* Ramsey, J. B. (1969). Tests for specification errors in classical linear least-squares regression analysis. Journal of the Royal Statistical Society B 31(2), 350-371.
* White, H. (1980). A heteroskedasticity-consistent covariance matrix estimator and a direct test for heteroskedasticity. Econometrica 48(4), 817-838.
* The full list is at the end of the notebook. Related work in this portfolio: the Jensen's alpha homework that comes
  before this one, and the Fama-French (1993) replication.
