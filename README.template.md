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
   {{results.profile.main.n_months}} months of returns, {{results.profile.main.first_month}} to
   {{results.profile.main.last_month}}, and regressed each one's excess return on the market's.
2. Betas run from {{results.market_model.beta_min:.2f}} ({{results.market_model.beta_min_asset}}) to
   {{results.market_model.beta_max:.2f}} ({{results.market_model.beta_max_asset}}), and the market explains a median
   {{results.market_model.r2_median:.0%}} of an asset's monthly variance.
3. Six tests check the model's assumptions. With 20 assets at 5%, each test rejects for about one asset by luck.
   Heteroskedasticity, autocorrelation and functional form come in at or near that rate. Normality does not:
   Jarque-Bera rejects for {{results.diagnostics.jb.n_reject}} of 20.
4. Robust standard errors change no verdict, and a 2,000-draw bootstrap gives the same standard errors as OLS. The
   brief's 10-iteration average carries noise of its own (about {{results.bootstrap.median_mc_sd_beta:.2f}} in beta),
   so it cannot check OLS.
5. Beta is the weak point. The Chow test finds a change between 2016-2020 and 2021-2025 for
   {{results.stability.chow.n_reject}} assets, against 1 by luck, and across assets the slope of new beta on old beta is
   {{results.stability.blume_slope:.2f}}: betas drift toward one, as Blume (1971) found.

In plain terms: the market model is a fair description of these assets over five years, except that its residuals
have fat tails and a stock's beta does not stay put from one five years to the next.

## What I changed from my first R version

| | First R version (`original_r/`) | This version | Why |
|---|---|---|---|
| Market | `{{config.market.price_index}}`, price only | `{{config.market.total_return_index}}` | asset prices include dividends, so the market must too |
| Months | {{results.r_crosscheck.n_months}} | {{results.profile.main.n_months}} | the first version lost January 2021 |
| Diagnostics | Breusch-Pagan, Durbin-Watson | also White, Breusch-Godfrey, Jarque-Bera, RESET | the lecture's list |
| Reading the counts | as they are | binomial test against the 5% luck rate | 20 tests at 5% reject about once with no violation |
| Bootstrap | 10 iterations | 10 as asked, 2,000, and the spread of the 10-iteration average | 10 draws cannot give a reliable standard error |
| Remedies | none | White (HC3) and Newey-West standard errors | the lecture's fixes |
| Stability | none | Chow test, Blume regression | the lecture's parameter-stability test |
| Cross-check | none | my Python on the first version's own data matches its numbers to {{results.r_crosscheck.max_bp_p:.0e}} | the same regressions in both languages |

## Results

The brief's 2x5 matrix (market model, 2021-2025):

{{table:matrix_2x5}}

ANOVA for the same five stocks:

{{table:anova}}

The diagnostic tests on all 20 assets. A binomial p below 0.05 means more rejections than luck:

{{table:diag_counts}}

![Diagnostic p-values](figures/fig2_diagnostic_pvalues.png)

The brief's bootstrap. The third column shows where 95% of other 10-iteration runs would land:

{{table:bootstrap}}

![Bootstrap distribution of beta](figures/fig3_bootstrap_beta.png)

The brief's 4x5 matrix (Fama-French three-factor model):

{{table:matrix_4x5}}

![Three-factor loadings](figures/fig5_ff3_loadings.png)

Beta in 2016-2020 against beta in 2021-2025. Points on the dashed line kept their beta:

![Beta stability](figures/fig4_beta_stability.png)

The Chow test rejects for {{results.stability.chow.rejected.0}}, {{results.stability.chow.rejected.1}},
{{results.stability.chow.rejected.2}} and {{results.stability.chow.rejected.3}} (binomial p =
{{results.stability.chow.binomial_p:.3f}}). Leaving the 2020 crash months out, a check I added after seeing the
results, gives {{results.stability.chow_ex_crash.n_reject}} rejections instead.

## Claims written down before the extension ran

Each claim was committed in `config.yaml` before the extension ran. The "Blind?" column says whether my first version
had already shown me the answer. {{results.n_claims_hold}} of {{results.n_claims}} hold, {{results.n_blind_hold}} of
the {{results.n_blind}} blind ones.

{{table:claims}}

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
`data/`, which is not committed. The run used prices retrieved {{results.snapshot.main.retrieved_utc}} and French's
file with the note "{{results.snapshot.main.french_ff3}}" A later download can differ slightly, because French revises
past factor returns and Yahoo adjusts past prices for new dividends. The seeds are in `config.yaml`, so the rest
repeats exactly.

## Method and limits

* OLS of monthly excess returns on the market's, one regression per asset. Breusch-Pagan in Koenker's form, White,
  Durbin-Watson with the p-value simulated with the regressors fixed, Breusch-Godfrey with
  {{config.extension.breusch_godfrey_lags}} lags, Jarque-Bera, and RESET with squared and cubed fitted values.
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
