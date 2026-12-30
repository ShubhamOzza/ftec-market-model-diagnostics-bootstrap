"""Write notebooks/Market_Model_Diagnostics.ipynb (executed afterwards with nbconvert).

Every regression, test and bootstrap runs live from the cached data in data/. Numbers in the prose are {{tokens}}
filled from reports/results.json and config.yaml by tools/render.py, so no result is typed by hand; check cells
confirm the live numbers equal the stored ones.

    python tools/make_notebook.py           write the notebook
    python tools/make_notebook.py --check   exit 1 if the notebook's text is out of date (used by the tests)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

OUT = ROOT / "notebooks" / "Market_Model_Diagnostics.ipynb"

CELLS = [
("md", """# Does the market model hold up for 20 diversified assets?

Homework 3 of Finance with R (UT Dallas MS FinTech, Spring 2026) takes the Homework 2 data and asks for a market model
per stock, an ANOVA, the model diagnostics, a 10-iteration bootstrap and the Fama-French three-factor model. This
notebook rebuilds my first R version in Python, with the data downloaded by code. Then it runs the full list of tests
from the course's lecture on the classical linear regression model (CLRM) and asks whether beta stays the same from
one five-year period to the next.

Short version. The market model's assumptions mostly hold. Heteroskedasticity, autocorrelation and a wrong functional
form are each rejected for no more assets than luck would give. Normality is the exception: Jarque-Bera rejects it for
{{results.diagnostics.jb.n_reject}} of 20 assets. Beta is the weak point. Across the 20 assets, betas from 2016-2020
predict 2021-2025 betas with a slope of only {{results.stability.blume_slope:.2f}}, so betas drift toward one, as Blume
(1971) found.

Main results.

* Market model, {{results.profile.main.first_month}} to {{results.profile.main.last_month}}: betas run from
  {{results.market_model.beta_min:.2f}} ({{results.market_model.beta_min_asset}}) to
  {{results.market_model.beta_max:.2f}} ({{results.market_model.beta_max_asset}}). The market explains a median
  {{results.market_model.r2_median:.0%}} of an asset's variance, and the F test is significant for
  {{results.market_model.n_F_significant}} of 20.
* Diagnostics, out of 20 assets at 5%: Breusch-Pagan rejects for {{results.diagnostics.bp.n_reject}}, White
  {{results.diagnostics.white.n_reject}}, Durbin-Watson {{results.diagnostics.dw.n_reject}}, Breusch-Godfrey
  {{results.diagnostics.bg.n_reject}}, RESET {{results.diagnostics.reset.n_reject}} and Jarque-Bera
  {{results.diagnostics.jb.n_reject}}. Luck alone gives about 1 per test.
* Bootstrap: the brief's 10-iteration average of beta has a run-to-run spread of about
  {{results.bootstrap.median_mc_sd_beta:.2f}}. With 2,000 draws, the bootstrap standard error is the OLS one (median
  ratio {{results.bootstrap.median_se_ratio:.2f}}).
* The Chow test finds a change in alpha and beta between 2016-2020 and 2021-2025 for
  {{results.stability.chow.n_reject}} assets, more than luck allows (p = {{results.stability.chow.binomial_p:.3f}}).
* All {{results.n_claims}} claims I wrote down before running the extension hold, {{results.n_blind_hold}} of them
  blind."""),

("md", """## 0. Setup

The code is in `src/mmdiag/`. This cell loads `config.yaml`, the stored results in `reports/results.json` (written by
`python -m mmdiag.run_all`) and two helpers that show a stored table or figure."""),

("code", """import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from mmdiag import data, models
from mmdiag.config import load_config

cfg = load_config()
res = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 20)
LEVEL = cfg["model"]["alpha_level"]
ASSETS, MT = list(cfg["universe"]), cfg["matrix_tickers"]

def tab(name):
    t = res["tables"][name]
    return pd.DataFrame(t["rows"], columns=t["columns"])

def fig(name):
    display(Image(str(ROOT / "figures" / name)))"""),

("md", """## 1. The assignment, and where I left off

The brief, in my words. Use the Homework 2 data (stock prices, the S&P 500 and the T-bill rate) and

1. run a market model for each stock and print alpha and beta as a labelled 2x5 matrix;
2. run an ANOVA and comment on the goodness of fit;
3. diagnose the model with residual plots, a normal plot, the Breusch-Pagan test and the Durbin-Watson test, and say
   whether the assumptions hold;
4. resample the data, refit 10 times and average the alphas and betas;
5. run the Fama-French three-factor model and print Alpha, Beta, Size and Value as a labelled 4x5 matrix.

The market model here is

    r_i,t - rf_t = alpha_i + beta_i (r_m,t - rf_t) + e_i,t

in excess returns, as in my first version. The brief's matrices have five columns, so they show five of the 20
assets: {{config.matrix_tickers.0}}, {{config.matrix_tickers.1}}, {{config.matrix_tickers.2}},
{{config.matrix_tickers.3}} and {{config.matrix_tickers.4}}, one large cap from each of five sectors. Every step also
runs on all 20.

My first R version (August 2026, unchanged in `original_r/`) did all five steps with the S&P 500 price index as the
market and {{results.r_crosscheck.n_months}} months. It found {{results.r_crosscheck.r_bp_rejections}} Breusch-Pagan
and {{results.r_crosscheck.r_dw_rejections}} Durbin-Watson rejections, called the residuals approximately normal, and
found bootstrap averages close to OLS. This is what I changed and why:"""),

("md", """| | First R version | This version | Why |
|---|---|---|---|
| Market | `{{config.market.price_index}}`, price only | `{{config.market.total_return_index}}`, dividends reinvested | with the price index every alpha absorbs the dividend yield (Homework 2) |
| Months | {{results.r_crosscheck.n_months}} | {{results.profile.main.n_months}} | the first version lost January 2021 |
| Diagnostics | Breusch-Pagan, Durbin-Watson | also White, Breusch-Godfrey, Jarque-Bera and RESET | the lecture's list; the brief's two tests miss non-normality and a wrong functional form |
| Reading the counts | as they are | each count against what luck gives | 20 tests at 5% reject about once with no violation at all |
| Bootstrap | 10 iterations | 10 as asked, then 2,000, and the run-to-run spread of a 10-iteration average | 10 draws cannot give a reliable standard error |
| Remedies | none | White (HC3) and Newey-West standard errors | the lecture's fixes for the two violations the brief tests |
| Stability | none | Chow test and beta drift between 2016-2020 and 2021-2025 | the lecture's parameter-stability test |"""),

("md", """## 2. The data

`data.panel` downloads monthly adjusted closes for the 20 assets and both S&P 500 indices from Yahoo Finance, and the
three-factor file (Mkt-RF, SMB, HML, RF) from Ken French's data library, and joins them by month. Returns are simple
returns; French's percentages are divided by 100. I load 2021-2025 for the homework and 2016-2020 for the stability
tests, and profile both."""),

("code", """pm, meta = data.panel(cfg, "main")
pe, _ = data.panel(cfg, "earlier")
print("prices retrieved", meta["retrieved_utc"], "|", meta["french_ff3"])
pd.DataFrame({"2021-2025": data.profile(pm, cfg), "2016-2020": data.profile(pe, cfg)})"""),

("md", """Both periods are complete: {{results.profile.main.n_months}} months each and no missing value. The largest
monthly move in 2021-2025 is {{results.profile.main.largest_abs_return:.0%}} ({{results.profile.main.largest_abs_return_asset}}).
The total-return index beats the price index by {{results.profile.main.mean_dividend_gap_monthly:.2%}} a month on
average, which is the dividend yield the first version left in its alphas. Five random rows show what the regressions
see:"""),

("code", """pm.sample(5, random_state=0)[MT + ["MKT_TR", "MKT_PRICE", "Mkt-RF", "SMB", "HML", "RF"]].round(4)"""),

("md", """Before using the new data, I check that my code reproduces the first version on that version's own saved
data. The check covers alpha, beta, R-squared, the Breusch-Pagan statistic and p-value, the Durbin-Watson statistic,
the ANOVA F and the three-factor coefficients. Each number is the largest gap across the 20 assets."""),

("code", """models.r_crosscheck(ROOT, cfg, np.random.default_rng(cfg["bootstrap"]["seed"] + 2))"""),

("md", """Everything matches to rounding: the largest gap is {{results.r_crosscheck.max_bp_p:.0e}}, inside the
{{config.checks.r_crosscheck_tolerance:.0e}} tolerance. The one number I cannot match exactly is the Durbin-Watson
p-value. R computes it exactly, and statsmodels does not offer it. So I simulate the statistic's distribution with the
regressors fixed ({{config.extension.durbin_watson_sims:,}} draws), and my p-values land within
{{results.r_crosscheck.dw_p_max_diff:.3f}} of R's."""),

("md", """## 3. Design

| Choice | What I used | Why |
|---|---|---|
| Model | excess-return market model, OLS | the brief's market model, in the form of the first version |
| Market | `{{config.market.total_return_index}}` | total return, like the asset prices |
| Period | {{config.periods.main.start}} to {{config.periods.main.end}} | the Homework 2 sample |
| Breusch-Pagan | Koenker's studentised form | R's `bptest` default, and it does not need normal errors |
| Durbin-Watson | one-sided (positive autocorrelation), p by simulation | R's `dwtest` default |
| Breusch-Godfrey | {{config.extension.breusch_godfrey_lags}} lags | a year of monthly lags; Durbin-Watson sees only the first |
| RESET | fitted values squared and cubed | Ramsey's test, as in the lecture |
| Homework bootstrap | pairs, {{config.bootstrap.homework_iterations}} iterations | the brief |
| Full bootstrap | pairs, {{config.bootstrap.full_iterations:,}} draws, and {{config.bootstrap.monte_carlo_repeats:,}} reruns of the 10-iteration average | enough for a standard error, an interval and the noise of the brief's average |
| Remedies | White HC3, and Newey-West with {{results.remedies.newey_west_lags}} lags | the lecture's fixes for heteroskedasticity and autocorrelation; the lag count follows Newey and West (1994) |
| Stability | Chow test, break at January 2021 | two equal five-year halves |
| Reading the counts | one-sided binomial test against 5% | is a column's number of rejections more than luck? |"""),

("md", """## 4. The market model (homework step 1)

One OLS regression per asset. The brief wants alpha and beta for five stocks in a labelled 2x5 matrix. The assert
checks the live fit against the stored run."""),

("code", """fits = {a: models.fit(pm, a) for a in ASSETS}
matrix = pd.DataFrame({a: fits[a].params.to_numpy() for a in MT}, index=["Alpha", "Beta"])
assert np.isclose(matrix.loc["Beta", "AAPL"], res["market_model"]["by_asset"]["AAPL"]["beta"])
matrix.round(5)"""),

("md", """Beta is how much a stock moves with the market. AAPL ({{results.market_model.by_asset.AAPL.beta:.2f}}) and
JPM ({{results.market_model.by_asset.JPM.beta:.2f}}) move about one for one with it. XOM
({{results.market_model.by_asset.XOM.beta:.2f}}), JNJ ({{results.market_model.by_asset.JNJ.beta:.2f}}) and KO
({{results.market_model.by_asset.KO.beta:.2f}}) move much less, as energy and consumer staples often do. Across all
20 assets, beta runs from {{results.market_model.beta_min:.2f}} ({{results.market_model.beta_min_asset}}) to
{{results.market_model.beta_max:.2f}} ({{results.market_model.beta_max_asset}}).

The alphas are fractions of a percent a month, and only {{results.market_model.n_alpha_significant}} is significant:
VFIAX's, which is negative and equal to the fund's fee (Homework 2). Had I kept the price index, the median alpha would
be higher by {{results.market_model.dividend_shift_median:.2%}} a month, the dividend yield."""),

("md", """## 5. ANOVA and goodness of fit (homework step 2)

The ANOVA splits each asset's variance into the part the market explains (SS model) and the rest (SS residual). The F
statistic compares the two per degree of freedom, and R-squared is SS model over the total. With one regressor, F is
the square of beta's t-ratio, and the code checks that for all 20 assets."""),

("code", """print("AAPL:", {k: round(v, 5) for k, v in models.anova(fits["AAPL"]).items()})
assert all(np.isclose(fits[a].fvalue, fits[a].tvalues.iloc[1] ** 2) for a in ASSETS)
tab("anova")"""),

("md", """The market explains a median {{results.market_model.r2_median:.0%}} of an asset's monthly variance. The
range runs from {{results.market_model.r2_min:.0%}} for {{results.market_model.r2_min_asset}} to
{{results.market_model.r2_max:.4%}} for VFIAX, which is an S&P 500 index fund. The F test is significant at 5% for
{{results.market_model.n_F_significant}} of 20 assets. The two exceptions are {{results.market_model.F_not_significant.0}}
and {{results.market_model.F_not_significant.1}}; over these years, oil prices drove the first and company news the
second. A low R-squared does not make the model wrong. It says most of a single stock's risk is its own, which is the
risk diversification removes."""),

("md", """## 6. Diagnostics (homework step 3)

The brief asks for residual plots, a normal plot, Breusch-Pagan and Durbin-Watson. First the plots for the five matrix
stocks. Each column has three panels: residuals against fitted values, where a funnel would mean heteroskedasticity;
residuals over time, where long waves would mean autocorrelation; and a normal Q-Q plot, where points off the line mean
non-normal residuals."""),

("code", """fig("fig1_residual_plots.png")"""),

("md", """I see no funnel in the top row and no long waves in the middle row. In the Q-Q plots, four of the five
stocks sit on the line. XOM's three largest residuals lie well above it: a right tail from months when oil stocks
jumped and the market did not.

Plots are judgement calls, so the tests come next. The course's CLRM lecture lists more tests than the brief. White's
test looks for heteroskedasticity of any form, where Breusch-Pagan looks only for variance that moves with the market.
Breusch-Godfrey looks for autocorrelation up to 12 lags, where Durbin-Watson sees only the first. Bera-Jarque tests
normality, and Ramsey's RESET tests the functional form. I run all six tests on all 20 assets. Each p-value tests the
assumption holding, so a small p is a violation."""),

("code", """rng = np.random.default_rng(0)
live = pd.DataFrame({a: models.diagnostics(fits[a], cfg, rng) for a in MT}).T.astype(float)
stored = pd.read_csv(ROOT / "reports" / "diagnostics_all20.csv", index_col=0)
assert np.allclose(live["bp_p"], stored.loc[MT, "bp_p"]) and np.allclose(live["jb_p"], stored.loc[MT, "jb_p"])
fig("fig2_diagnostic_pvalues.png")"""),

("md", """With 20 assets and a 5% level, each test rejects for about one asset even when every assumption holds. So the
question for each column is whether it has more outlined cells than that. The binomial p-value in the last column
answers it: a small value means more rejections than luck."""),

("code", """tab("diag_counts")"""),

("md", """Constant variance holds for most assets. Breusch-Pagan rejects for {{results.diagnostics.bp.n_reject}}
(binomial p = {{results.diagnostics.bp.binomial_p:.2f}}) and White for {{results.diagnostics.white.n_reject}}
(p = {{results.diagnostics.white.binomial_p:.2f}}), neither more than luck. AMZN and O fail both tests, so for those
two I would use robust standard errors (section 7).

I find no autocorrelation to speak of. Durbin-Watson rejects for {{results.diagnostics.dw.n_reject}} assets and
Breusch-Godfrey for {{results.diagnostics.bg.n_reject}}, and the median first-order correlation of the residuals is
{{results.diagnostics.median_lag1_corr:+.2f}}. Monthly returns of liquid stocks should look like that. RESET rejects
the linear form for {{results.diagnostics.reset.n_reject}}, again no more than luck.

Normality fails. Jarque-Bera rejects for {{results.diagnostics.jb.n_reject}} of 20 assets, with a binomial p-value of
{{results.diagnostics.jb.binomial_p:.1e}}. VFIAX has the fattest tails (excess kurtosis
{{results.diagnostics.max_kurtosis:.1f}}): its residuals are tiny tracking differences with a few odd months. XOM's
residuals are skewed to the right (skewness {{results.diagnostics.by_asset.XOM.resid_skew:.2f}}), as the Q-Q plot
showed. Fat tails in monthly returns are nothing new. With 60 months the t-tests on beta are still close to right,
because each estimate averages many residuals, but a normal model understates how often large losses happen.

Taken together, {{results.diagnostics.n_assets_any_rejection}} of 20 assets fail at least one of the six tests. With
six independent tests and no violation, about {{results.diagnostics.expected_any_rejection_if_independent:.0f}} would,
and most of the excess comes from the normality column."""),

("md", """## 7. Remedies: robust standard errors

The lecture's remedy for heteroskedasticity is White's standard errors, and for autocorrelation Newey-West's. Both
leave the estimates alone and correct only the standard errors. If the violations in section 6 matter, the corrected
errors should differ from OLS and change some verdicts. The table shows each one as a ratio to the OLS error."""),

("code", """rem = pd.DataFrame({a: models.remedies(pm, a, cfg) for a in ASSETS}).T.astype(float)
ratios = rem[["beta_se_hc3", "beta_se_nw"]].div(rem["beta_se_ols"], axis=0)
ratios.columns = ["White HC3 / OLS", "Newey-West / OLS"]
ratios.describe().loc[["50%", "min", "max"]].round(2)"""),

("md", """White's errors for beta are a median {{results.remedies.median_beta_se_ratio_hc3:.2f}} times the OLS ones,
and at most {{results.remedies.max_beta_se_ratio_hc3:.2f}} times for {{results.remedies.max_beta_se_ratio_hc3_asset}},
one of the two assets that failed both variance tests. Newey-West's are a median
{{results.remedies.median_beta_se_ratio_nw:.2f}} times the OLS ones. No alpha changes its significance verdict under
either correction, so the violations found in section 6 change no conclusion here."""),

("md", """## 8. The bootstrap (homework step 4)

The brief's procedure is a pairs bootstrap: draw 60 months with replacement, keeping each month's stock and market
return together, refit, repeat 10 times and average. I run it as asked, with a fixed seed. Then I ask two questions the
brief does not. How much would a different set of 10 draws change the average? And what do 2,000 draws say about
beta's uncertainty? The code loops over the assets in the stored run's order, so the random draws are the same."""),

("code", """rng_home = np.random.default_rng(cfg["bootstrap"]["homework_seed"])
rng_full = np.random.default_rng(cfg["bootstrap"]["seed"])
bs = {a: models.bootstraps(pm, a, cfg, rng_home, rng_full) for a in ASSETS}
stored = pd.read_csv(ROOT / "reports" / "bootstrap_all20.csv", index_col=0)
assert np.isclose(bs["AAPL"]["home_beta"], stored.loc["AAPL", "home_beta"])
pd.DataFrame({a: {"Alpha, 10-iteration average": bs[a]["home_alpha"], "Beta, 10-iteration average": bs[a]["home_beta"]}
              for a in MT}).round(4)"""),

("code", """tab("bootstrap")"""),

("code", """fig("fig3_bootstrap_beta.png")"""),

("md", """My 10-iteration averages sit near the OLS betas, a median {{results.bootstrap.median_abs_home_minus_ols_beta:.3f}}
away. The green band shows where 95% of other 10-iteration runs would land, and the standard deviation of a
10-iteration average is a median {{results.bootstrap.median_mc_sd_beta:.2f}}. That is
{{results.bootstrap.median_mc_sd_over_se:.2f}} times the bootstrap standard error, close to the 1/sqrt(10) =
{{results.bootstrap.theory_mc_sd_over_se:.2f}} that theory predicts. So the brief's average is another estimate of
beta with noise of its own; it does not check OLS. For {{results.bootstrap.n_home_outside_mc95}} asset
({{results.bootstrap.home_outside_mc95.0}}) my run landed outside its own 95% band, which is about what 20
assets at 95% should give.

With 2,000 draws the bootstrap gives a usable standard error. It is a median {{results.bootstrap.median_se_ratio:.2f}}
times the OLS one, from {{results.bootstrap.min_se_ratio:.2f}} for {{results.bootstrap.min_se_ratio_asset}} to
{{results.bootstrap.max_se_ratio:.2f}} for {{results.bootstrap.max_se_ratio_asset}}. The largest ratio is again O, one
of the two heteroskedastic assets, where the pairs bootstrap widens the interval just as White's errors do."""),

("md", """## 9. The Fama-French three-factor model (homework step 5)

Fama and French (1993) add two factors to the market. SMB is small minus big stocks, and HML is high minus low
book-to-market (value minus growth). The brief calls their loadings Size and Value and asks for a 4x5 matrix."""),

("code", """f3 = {a: models.fit(pm, a, model="ff3") for a in ASSETS}
m4 = pd.DataFrame({a: f3[a].params.to_numpy() for a in MT}, index=["Alpha", "Beta", "Size", "Value"])
assert np.isclose(m4.loc["Value", "JPM"], res["ff3"]["by_asset"]["JPM"]["value"])
m4.round(4)"""),

("code", """fig("fig5_ff3_loadings.png")"""),

("md", """The loadings fit what these companies are. JPM ({{results.ff3.by_asset.JPM.value:+.2f}}) and XOM
({{results.ff3.by_asset.XOM.value:+.2f}}) load strongly on value, the side that is cheap relative to book value. AAPL
({{results.ff3.by_asset.AAPL.value:+.2f}}, t = {{results.ff3.by_asset.AAPL.value_t:.1f}}) loads on growth. KO has the
most negative size loading ({{results.ff3.by_asset.KO.size:+.2f}}, t = {{results.ff3.by_asset.KO.size_t:.1f}}), so it
behaves like the largest stocks. Adding the value factor moves XOM's market beta from
{{results.market_model.by_asset.XOM.beta:.2f}} to {{results.ff3.by_asset.XOM.beta:.2f}}: part of what looked like low
market risk was exposure to value.

Across all 20 assets, the value loading is significant for {{results.ff3.n_value_significant}} and the size loading for
{{results.ff3.n_size_significant}}. The median adjusted R-squared rises from {{results.market_model.adj_r2_median:.2f}}
under the market model to {{results.ff3.adj_r2_median:.2f}}."""),

("md", """## 10. Is beta stable? 2016-2020 against 2021-2025

Everything above assumes one alpha and one beta for the whole period. The lecture's test of that is the Chow test:
fit the model on each half and on both together, and ask whether the two halves fit much better than the pooled
regression. My halves are 2016-2020 and 2021-2025, so the test asks whether alpha and beta changed between the two."""),

("code", """ch = pd.DataFrame({a: models.chow(pe, pm, a) for a in ASSETS}).T.astype(float)
stored = pd.read_csv(ROOT / "reports" / "chow_all20.csv", index_col=0)
assert np.allclose(ch["p"], stored.loc[ASSETS, "p"])
tab("chow")"""),

("md", """The Chow test rejects for {{results.stability.chow.n_reject}} assets, {{results.stability.chow.rejected.0}},
{{results.stability.chow.rejected.1}}, {{results.stability.chow.rejected.2}} and {{results.stability.chow.rejected.3}},
against 1 expected by luck (binomial p = {{results.stability.chow.binomial_p:.3f}}). The two oil companies' betas fell
by half or more: XOM's went from {{results.stability.by_asset.XOM.beta_1:.2f}} to
{{results.stability.by_asset.XOM.beta_2:.2f}} and CVX's from {{results.stability.by_asset.CVX.beta_1:.2f}} to
{{results.stability.by_asset.CVX.beta_2:.2f}}. In 2020 oil stocks crashed with the market; in 2022 they rose while it
fell. NEE's beta went the other way, from {{results.stability.by_asset.NEE.beta_1:.2f}} to
{{results.stability.by_asset.NEE.beta_2:.2f}}, and so did PLD's, from {{results.stability.by_asset.PLD.beta_1:.2f}} to
{{results.stability.by_asset.PLD.beta_2:.2f}}. My reading is that utilities and REITs are sensitive to interest rates,
and in 2022 rising rates pushed stocks and these assets down together.

The plot shows all 20 assets. Points on the dashed line kept their beta. The blue line is the fit across assets."""),

("code", """fig("fig4_beta_stability.png")
fit_b = stats.linregress(ch["beta_1"], ch["beta_2"])
assert np.isclose(fit_b.slope, res["stability"]["blume_slope"])
print(f"slope {fit_b.slope:.2f} (s.e. {fit_b.stderr:.2f}), correlation {fit_b.rvalue:.2f}")"""),

("md", """The cross-sectional slope is {{results.stability.blume_slope:.2f}} (standard error
{{results.stability.blume_slope_se:.2f}}, 95% interval {{results.stability.blume_slope_lo:.2f}} to
{{results.stability.blume_slope_hi:.2f}}), and the correlation between the two periods' betas is
{{results.stability.beta_corr:.2f}}. A slope below one means high betas tend to fall and low betas tend to rise.
{{results.stability.n_beta_closer_to_one}} of the 20 betas moved closer to one, and the average beta moved by
{{results.stability.mean_abs_beta_change:.2f}} in absolute terms. Blume (1971) found the same pull toward one for NYSE
stocks. In practice, a beta estimated on the last five years is a noisy guess of the next five, and shrinking it
toward one gives a better guess.

My proposal expected the 2020 crash to drive these results. To check, I left out
{{results.stability.chow_ex_crash.n_months_dropped}} crash months ({{config.post_hoc.crash_months.start}} to
{{config.post_hoc.crash_months.end}}) from 2016-2020 and reran the Chow test. I added this check after seeing the
results, so it is not pre-registered."""),

("code", """cm = cfg["post_hoc"]["crash_months"]
pe_ex = pe.drop(index=pd.period_range(cm["start"], cm["end"], freq="M"))
ch_ex = pd.DataFrame({a: models.chow(pe_ex, pm, a) for a in ASSETS}).T.astype(float)
assert (ch_ex["p"] < LEVEL).sum() == res["stability"]["chow_ex_crash"]["n_reject"]
both = pd.DataFrame({"p, all months": ch["p"], "p, crash left out": ch_ex["p"],
                     "beta 2016-2020, all months": ch["beta_1"], "beta 2016-2020, crash left out": ch_ex["beta_1"],
                     "beta 2021-2025": ch["beta_2"]})
both[(both["p, all months"] < LEVEL) | (both["p, crash left out"] < LEVEL)].round(3)"""),

("md", """Without the crash months the Chow test rejects for more assets, not fewer:
{{results.stability.chow_ex_crash.n_reject}} instead of {{results.stability.chow.n_reject}} (binomial p =
{{results.stability.chow_ex_crash.binomial_p:.4f}}). The crash months had huge residuals, and they made the 2016-2020
fit noisy enough to hide changes. With them gone, DUK and O join NEE. In the calm months before 2020 their betas were
{{results.stability.chow_ex_crash.by_asset.DUK.beta_1:.2f}} (DUK), {{results.stability.chow_ex_crash.by_asset.O.beta_1:.2f}}
(O) and {{results.stability.chow_ex_crash.by_asset.NEE.beta_1:.2f}} (NEE); after it they were
{{results.stability.by_asset.DUK.beta_2:.2f}}, {{results.stability.by_asset.O.beta_2:.2f}} and
{{results.stability.by_asset.NEE.beta_2:.2f}}. HON and VFIAX join too. VFIAX's two betas differ only in the third
decimal place ({{results.stability.chow_ex_crash.by_asset.VFIAX.beta_1:.3f}} against
{{results.stability.by_asset.VFIAX.beta_2:.3f}}), and the test flags that only because the fund's residuals are tiny.
CVX and PLD drop below significance, so their rejections did lean on the crash. The conclusion that betas changed holds
either way."""),

("md", """## 11. The claims

I wrote these claims into `config.yaml` and committed them before running any of the extension. The blind column says
whether my first R version had already shown me the answer."""),

("code", """tab("claims")"""),

("md", """{{results.n_claims_hold}} of {{results.n_claims}} claims hold, and {{results.n_blind_hold}} of the
{{results.n_blind}} blind ones. Two claims were not blind, c1 and c8, because the R run printed the Breusch-Pagan
results and both models' R-squared."""),

("md", """## 12. Re-evaluation

This section reads the results against the brief, my first version and my proposal."""),

("md", """### What holds

The brief's five steps all reproduce, and my code matches the first version on its own data to rounding. The main
conclusion of the first version also survives: for most assets the market model's assumptions about variance,
autocorrelation and functional form hold, and the bootstrap agrees with OLS. All eight claims hold.

### What does not

Normality does not hold. My first version said the residuals were approximately normal with slightly heavy tails.
Jarque-Bera rejects normality for {{results.diagnostics.jb.n_reject}} of 20 assets, well beyond luck. Beta is not
constant over time either, which the first version never tested.

### Why, in order

1. The first version judged normality from five Q-Q plots. Four of the five look fine, and five plots cannot show how
   often the problem appears across 20 assets.
2. It read the number of assets passing each test as support without asking how many would fail by luck. The
   conclusion was right for variance and autocorrelation, but the luck comparison is what shows it.
3. It used the 10-iteration bootstrap as a check on OLS. Ten draws give an average with noise of
   {{results.bootstrap.median_mc_sd_beta:.2f}}, so the closeness it found tells us little.

### What I got wrong

In the first version: the normality verdict, the reading of the 10-iteration bootstrap, and the price index as the
market. In this rebuild, my proposal expected the 2020 crash to dominate the stability test. It did not: leaving the
crash out gives more rejections.

### Against my proposal"""),

("md", """| What I proposed or expected | What happened |
|---|---|
| Heteroskedasticity, autocorrelation and RESET counts no more than luck (c1 to c4) | held: {{results.claims.c1_bp_is_luck.value}}; {{results.claims.c2_white_is_luck.value}}; {{results.claims.c3_bg_is_luck.value}}; {{results.claims.c4_reset_is_luck.value}} |
| Bootstrap standard error close to OLS (c5) | held: {{results.claims.c5_bootstrap_se_close.value}} |
| Betas change between the periods (c6) | held: {{results.claims.c6_chow_unstable.value}} |
| Betas move toward one (c7) | held: {{results.claims.c7_beta_toward_one.value}} |
| The three-factor model explains more (c8) | held: {{results.claims.c8_ff3_explains_more.value}} |
| Breusch-Godfrey has low power with 60 months | it rejected for none, so I cannot separate "no autocorrelation" from "low power"; the residuals' median lag-1 correlation of {{results.diagnostics.median_lag1_corr:+.2f}} points to none |
| Simulated Durbin-Watson p-values match R's exact ones | within {{results.r_crosscheck.dw_p_max_diff:.3f}} |
| The 2020 crash dominates the stability test | wrong: without it, {{results.stability.chow_ex_crash.n_reject}} assets reject instead of {{results.stability.chow.n_reject}} |"""),

("md", """### Changes after pre-registration

* I added the crash-months check (section 10) after seeing the results. It sits under `post_hoc` in `config.yaml`
  and does not change any claim or pass mark.
* I stored a few extra per-asset numbers (Chow betas, residual skewness, the first version's rejection counts, the
  Newey-West lag) so the text can quote them. No method changed.

### Limitations

* Sixty months per period is short. Jarque-Bera and Breusch-Godfrey have little power at this size, and Jarque-Bera
  relies on a large-sample approximation.
* The binomial luck test treats the 20 assets as independent. They are not: XOM and CVX, or NEE and DUK, share much of
  their news. Correlated tests make the count more variable than the binomial says, so the binomial p-values are too
  small. The Jarque-Bera result is strong enough to survive this; the Chow result less clearly.
* The Chow test assumes the same error variance in both periods. The crash check shows this matters.
* The 20 assets are the Homework 2 universe, picked by hand, not a random sample of stocks.
* The machine learning life cycle mostly does not apply: nothing is predicted, so there is no training and test split.
  The earlier period plays the out-of-sample role in the stability test.

### If I took this further

* Estimate rolling betas to see when they change, not only whether.
* Compare raw, Blume-adjusted and Vasicek-shrunk betas as forecasts of the next period's beta.
* Use a wild bootstrap for the heteroskedastic assets, which keeps each month's variance with its own residual.
* Fit a GARCH or Student-t model for the fat-tailed residuals and see how much tail risk the normal model misses."""),

("md", """## 13. Wrap up

Does the market model hold up for these 20 assets? Mostly. For 2021-2025 its assumptions about variance,
autocorrelation and functional form hold about as well as luck allows, robust standard errors change no verdict, and
the bootstrap agrees with OLS. The residuals are not normal, which matters more for tail risk than for the estimates.
The model's real weakness is that beta is not a fixed property of a stock. Between 2016-2020 and 2021-2025 betas
changed for more assets than chance explains, and on average they moved toward one."""),

("md", """## References

* Blume, M. E. (1971). On the assessment of risk. Journal of Finance 26(1), 1-10.
* Breusch, T. S. (1978). Testing for autocorrelation in dynamic linear models. Australian Economic Papers 17(31), 334-355.
* Breusch, T. S. and Pagan, A. R. (1979). A simple test for heteroscedasticity and random coefficient variation. Econometrica 47(5), 1287-1294.
* Chow, G. C. (1960). Tests of equality between sets of coefficients in two linear regressions. Econometrica 28(3), 591-605.
* Durbin, J. and Watson, G. S. (1950). Testing for serial correlation in least squares regression. I. Biometrika 37(3/4), 409-428.
* Efron, B. (1979). Bootstrap methods: another look at the jackknife. Annals of Statistics 7(1), 1-26.
* Fama, E. F. and French, K. R. (1993). Common risk factors in the returns on stocks and bonds. Journal of Financial Economics 33(1), 3-56.
* Godfrey, L. G. (1978). Testing against general autoregressive and moving average error models when the regressors include lagged dependent variables. Econometrica 46(6), 1293-1301.
* Jarque, C. M. and Bera, A. K. (1987). A test for normality of observations and regression residuals. International Statistical Review 55(2), 163-172.
* Koenker, R. (1981). A note on studentizing a test for heteroscedasticity. Journal of Econometrics 17(1), 107-112.
* MacKinnon, J. G. and White, H. (1985). Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties. Journal of Econometrics 29(3), 305-325.
* Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. Econometrica 55(3), 703-708.
* Newey, W. K. and West, K. D. (1994). Automatic lag selection in covariance matrix estimation. Review of Economic Studies 61(4), 631-653.
* Ramsey, J. B. (1969). Tests for specification errors in classical linear least-squares regression analysis. Journal of the Royal Statistical Society B 31(2), 350-371.
* White, H. (1980). A heteroskedasticity-consistent covariance matrix estimator and a direct test for heteroskedasticity. Econometrica 48(4), 817-838.
* Course material: Finance with R lecture "CLRM model specification and remedies" (UT Dallas, Spring 2026).
* Data: Yahoo Finance monthly adjusted closes; Ken French's data library (three factors, monthly)."""),
]


def build(ctx: dict) -> nbf.NotebookNode:
    cells = []
    for kind, text in CELLS:
        if kind == "md":
            cells.append(nbf.v4.new_markdown_cell(render_text(text, ctx)))
        else:
            cells.append(nbf.v4.new_code_cell(text))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def markdown_of(nb) -> list[str]:
    return [c["source"] for c in nb["cells"] if c["cell_type"] == "markdown"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    nb = build(load_context(ROOT))
    if args.check:
        current = nbf.read(OUT, as_version=4) if OUT.exists() else None
        if current is None or markdown_of(current) != markdown_of(nb):
            print("out of date:", OUT.relative_to(ROOT))
            sys.exit(1)
        print("up to date")
    else:
        OUT.parent.mkdir(exist_ok=True)
        nbf.write(nb, OUT)
        print(OUT.relative_to(ROOT))
