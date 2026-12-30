# Research log

One entry per commit, mistakes included.

## 1. First R version (August 2026, commit d92a640)

I wrote the homework up on my own in R, on the Homework 2 data: 20 assets, monthly prices from Yahoo through quantmod,
the three-factor file from Ken French's library, and the S&P 500 price index `^GSPC` as the market. The price download
started in January 2021, so the first return was February and the sample had 59 months. The script printed the 2x5
and 4x5 matrices, an ANOVA for five stocks, residual and Q-Q plots, Breusch-Pagan and Durbin-Watson for all 20, and a
10-iteration bootstrap.

Breusch-Pagan rejected for 3 of 20 assets and Durbin-Watson for 3. I called the residuals approximately normal with
slightly heavy tails, and I read the bootstrap averages being close to OLS as support for the estimates. Both readings
were too quick, as entry 3 shows. This version is kept unchanged in `original_r/`.

## 2. Inputs recorded, extension pre-registered (30 December 2026, commit f4b13b8)

Before writing any new code I put the homework's inputs in `config.yaml` (universe, matrix tickers, periods, the 10
bootstrap iterations, the 5% level) and labelled them as recorded after submission. Then I wrote eight claims for the
extension, each with a pass mark, and marked whether the R run had already shown me the answer. Two had: c1, the
Breusch-Pagan count, and c8, the three-factor R-squared. The other six are blind. `docs/proposal.md` lists the tests
from the course's CLRM lecture that I planned to add, and the problems I expected.

## 3. Rebuild in Python, the lecture's tests, beta stability (30 December 2026)

First the cross-check. On the R version's own merged data my Python code reproduces alpha, beta, R-squared, the
Breusch-Pagan statistic and p-value, the Durbin-Watson statistic, the ANOVA F and the three-factor coefficients to
rounding. statsmodels has no exact Durbin-Watson p-value, so I simulate it with the regressors fixed; the simulated
p-values are within 0.01 of R's exact ones.

Then the new data, with the total-return index as the market and 60 months. Breusch-Pagan, White, Durbin-Watson,
Breusch-Godfrey and RESET all reject for no more assets than luck allows (c1 to c4 hold). Jarque-Bera rejects for 6 of
20, so my first version's "approximately normal" was wrong. Robust standard errors change no alpha verdict. The
2,000-draw bootstrap gives standard errors a median 1.01 times the OLS ones (c5 holds). Rerunning the brief's
10-iteration bootstrap 1,000 times showed that its average moves by about 0.05 in beta from run to run, so the
closeness my first version saw was not evidence of anything.

The Chow test rejects equal alpha and beta in 2016-2020 and 2021-2025 for 4 assets (XOM, CVX, NEE, PLD), binomial
p = 0.016 (c6 holds), and the slope of new beta on old beta is 0.48 (c7 holds). The three-factor model raises the
median adjusted R-squared from 0.35 to 0.41 (c8 holds).

My proposal expected the 2020 crash to dominate the stability test. After seeing the results I added a check that
leaves out February to April 2020, recorded under `post_hoc` in `config.yaml`. It gives 6 rejections instead of 4, so
the expectation was wrong: the crash months made the earlier fit noisy and hid changes. I also stored a few per-asset
numbers in `results.json` so the text can quote them; no method changed.

Two figure fixes after looking at them: the gridlines were drawn over the bars in the three-factor chart, and labels
overlapped in the beta-stability scatter, which now uses leader lines for labels that had to move.

## References

* Blume, M. E. (1971). On the assessment of risk. Journal of Finance 26(1), 1-10.
* Chow, G. C. (1960). Tests of equality between sets of coefficients in two linear regressions. Econometrica 28(3), 591-605.
* Jarque, C. M. and Bera, A. K. (1987). A test for normality of observations and regression residuals. International Statistical Review 55(2), 163-172.
