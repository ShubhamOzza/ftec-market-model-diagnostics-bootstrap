"""Market model, ANOVA, the diagnostic tests of the course's CLRM lecture, bootstraps, Chow test and the R cross-check.

The market model here is the excess-return form of the first version:  r_i - rf = alpha + beta (r_m - rf) + e.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan, het_white, linear_reset
from statsmodels.stats.stattools import durbin_watson

MARKETS = {"price": "MKT_PRICE", "total_return": "MKT_TR"}


def newey_west_lags(T: int, setting) -> int:
    return int(math.floor(4 * (T / 100) ** (2 / 9))) if setting == "auto" else int(setting)


def design(p: pd.DataFrame, model: str, market: str = "total_return") -> pd.DataFrame:
    """Regressors with a constant. 'market': excess market return. 'ff3': French's Mkt-RF, SMB, HML."""
    if model == "market":
        X = pd.DataFrame({"MKT": p[MARKETS[market]] - p["RF"]}, index=p.index)
    else:
        X = p[["Mkt-RF", "SMB", "HML"]].copy()
    return sm.add_constant(X, has_constant="add")


def excess(p: pd.DataFrame, asset: str) -> pd.Series:
    return p[asset] - p["RF"]


def fit(p, asset, model="market", market="total_return"):
    return sm.OLS(excess(p, asset), design(p, model, market)).fit()


def anova(res) -> dict:
    """The ANOVA table of a regression: explained and residual sums of squares, F and its p-value."""
    ssr, sse = float(res.ess), float(res.ssr)
    df1, df2 = int(res.df_model), int(res.df_resid)
    F = (ssr / df1) / (sse / df2)
    return {"ss_model": ssr, "ss_resid": sse, "ss_total": ssr + sse, "df_model": df1, "df_resid": df2,
            "F": F, "F_p": float(stats.f.sf(F, df1, df2)), "r2": ssr / (ssr + sse), "adj_r2": float(res.rsquared_adj)}


def dw_pvalue(resid: np.ndarray, X: np.ndarray, n_sims: int, rng) -> float:
    """One-sided p-value of Durbin-Watson against positive autocorrelation (as R's lmtest::dwtest).

    The exact null distribution of DW depends on X. Simulate it: draw normal errors, take their OLS residuals on the
    same X, compute DW, and count how often it is at or below the observed value.
    """
    dw = durbin_watson(resid)
    M = np.eye(len(X)) - X @ np.linalg.pinv(X)
    e = M @ rng.standard_normal((len(X), n_sims))
    d = (np.diff(e, axis=0) ** 2).sum(axis=0) / (e ** 2).sum(axis=0)
    return float((d <= dw).mean())


def diagnostics(res, cfg: dict, rng) -> dict:
    """Every test the CLRM lecture lists, on one fitted regression. Each p-value tests the assumption holding."""
    e, X = res.resid.to_numpy(), res.model.exog
    ext = cfg["extension"]
    bp = het_breuschpagan(e, X)                         # Koenker's studentised version, as R's bptest default
    wh = het_white(e, X)
    bg = acorr_breusch_godfrey(res, nlags=ext["breusch_godfrey_lags"])
    jb = stats.jarque_bera(e)
    rs = linear_reset(res, power=ext["reset_power"], use_f=True)
    return {"bp_stat": float(bp[0]), "bp_p": float(bp[1]), "white_stat": float(wh[0]), "white_p": float(wh[1]),
            "dw_stat": float(durbin_watson(e)), "dw_p": dw_pvalue(e, X, ext["durbin_watson_sims"], rng),
            "bg_stat": float(bg[0]), "bg_p": float(bg[1]), "jb_stat": float(jb.statistic), "jb_p": float(jb.pvalue),
            "reset_F": float(rs.fvalue), "reset_p": float(rs.pvalue), "resid_skew": float(stats.skew(e)),
            "resid_excess_kurtosis": float(stats.kurtosis(e)),
            "resid_lag1_corr": float(np.corrcoef(e[:-1], e[1:])[0, 1])}


def remedies(p, asset, cfg, market="total_return") -> dict:
    """Standard errors of alpha and beta under OLS, White (HC3) and Newey-West."""
    y, X = excess(p, asset), design(p, "market", market)
    lags = newey_west_lags(len(p), cfg["extension"]["newey_west_lags"])
    out = {}
    for name, kw in (("ols", {}), ("hc3", {"cov_type": "HC3"}), ("nw", {"cov_type": "HAC", "cov_kwds": {"maxlags": lags}})):
        r = sm.OLS(y, X).fit(**kw)
        out[f"alpha_se_{name}"], out[f"beta_se_{name}"] = float(r.bse.iloc[0]), float(r.bse.iloc[1])
        out[f"alpha_t_{name}"], out[f"alpha_p_{name}"] = float(r.tvalues.iloc[0]), float(r.pvalues.iloc[0])
    return out


def _ols_ab(y: np.ndarray, x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Alpha and beta for every row of an index matrix (draws x T), vectorised."""
    yb, xb = y[idx], x[idx]
    xm, ym = xb.mean(axis=1, keepdims=True), yb.mean(axis=1, keepdims=True)
    beta = ((xb - xm) * (yb - ym)).sum(axis=1) / ((xb - xm) ** 2).sum(axis=1)
    alpha = ym[:, 0] - beta * xm[:, 0]
    return np.column_stack([alpha, beta])


def bootstraps(p, asset, cfg, rng_home, rng_full, market="total_return") -> dict:
    """The homework's 10-iteration pairs bootstrap, then the full one and the Monte Carlo spread of a 10-draw average.

    Pairs (case) bootstrap: draw T months with replacement, keeping each month's asset and market return together,
    refit, and average. The full run uses many more draws for a standard error and a 95% percentile interval. The
    Monte Carlo repeat reruns the 10-iteration procedure many times to show how much its average moves.
    """
    b = cfg["bootstrap"]
    y = excess(p, asset).to_numpy()
    x = (p[MARKETS[market]] - p["RF"]).to_numpy()
    T = len(y)
    home = _ols_ab(y, x, rng_home.integers(0, T, (b["homework_iterations"], T)))
    full = _ols_ab(y, x, rng_full.integers(0, T, (b["full_iterations"], T)))
    reps = _ols_ab(y, x, rng_full.integers(0, T, (b["monte_carlo_repeats"] * b["homework_iterations"], T)))
    reps = reps.reshape(b["monte_carlo_repeats"], b["homework_iterations"], 2).mean(axis=1)
    return {"home_alpha": float(home[:, 0].mean()), "home_beta": float(home[:, 1].mean()),
            "home_beta_sd": float(home[:, 1].std(ddof=1)),
            "full_alpha_se": float(full[:, 0].std(ddof=1)), "full_beta_se": float(full[:, 1].std(ddof=1)),
            "full_beta_lo": float(np.percentile(full[:, 1], 2.5)), "full_beta_hi": float(np.percentile(full[:, 1], 97.5)),
            "full_beta_mean": float(full[:, 1].mean()),
            "mc_sd_of_10avg_beta": float(reps[:, 1].std(ddof=1)), "mc_sd_of_10avg_alpha": float(reps[:, 0].std(ddof=1)),
            "mc_10avg_beta_lo": float(np.percentile(reps[:, 1], 2.5)), "mc_10avg_beta_hi": float(np.percentile(reps[:, 1], 97.5)),
            "mc_draws_beta": reps[:, 1].tolist()}


def chow(p1: pd.DataFrame, p2: pd.DataFrame, asset: str, market="total_return") -> dict:
    """Chow (1960) test that alpha and beta are equal in two periods (the lecture's steps: pooled vs separate RSS)."""
    r1, r2 = fit(p1, asset, market=market), fit(p2, asset, market=market)
    pooled = fit(pd.concat([p1, p2]), asset, market=market)
    k, T = 2, len(p1) + len(p2)
    rss_u = r1.ssr + r2.ssr
    F = ((pooled.ssr - rss_u) / k) / (rss_u / (T - 2 * k))
    return {"F": float(F), "p": float(stats.f.sf(F, k, T - 2 * k)), "beta_1": float(r1.params.iloc[1]),
            "beta_2": float(r2.params.iloc[1]), "alpha_1": float(r1.params.iloc[0]), "alpha_2": float(r2.params.iloc[0])}


def count_vs_luck(pvals: pd.Series, level: float) -> dict:
    """How many of n tests reject at `level`, and the one-sided binomial p-value of that count under no violation."""
    n, k = len(pvals), int((pvals < level).sum())
    return {"n": n, "n_reject": k, "rejected": pvals[pvals < level].index.tolist(), "expected": n * level,
            "binomial_p": float(stats.binom.sf(k - 1, n, level))}


def r_crosscheck(root, cfg: dict, rng) -> dict:
    """My regressions and tests on the first R version's own data against its saved results."""
    o = root / "original_r" / "outputs"
    m = pd.read_csv(o / "merged_monthly_dataset.csv")
    assets = list(cfg["universe"])
    mm, dg = pd.read_csv(o / "market_model_all20.csv").set_index("Ticker"), pd.read_csv(o / "diagnostics_bp_dw_all20.csv").set_index("Ticker")
    f3, an = pd.read_csv(o / "ff3_model_all20.csv").set_index("Ticker"), pd.read_csv(o / "anova_summary_5tickers.csv").set_index("Ticker")
    X1 = sm.add_constant(m[["MktRF_excess"]])
    X3 = sm.add_constant(m[["MktRF", "SMB", "HML"]])
    rows = {}
    for a in assets:
        y = m[a] - m["RF"]
        r1, r3 = sm.OLS(y, X1).fit(), sm.OLS(y, X3).fit()
        bp = het_breuschpagan(r1.resid, X1)
        rows[a] = {"alpha": abs(r1.params.iloc[0] - mm.loc[a, "Alpha"]), "beta": abs(r1.params.iloc[1] - mm.loc[a, "Beta"]),
                   "r2": abs(r1.rsquared - mm.loc[a, "R2"]), "bp_stat": abs(bp[0] - dg.loc[a, "BP_stat"]),
                   "bp_p": abs(bp[1] - dg.loc[a, "BP_pvalue"]), "dw_stat": abs(durbin_watson(r1.resid) - dg.loc[a, "DW_stat"]),
                   "dw_p": abs(dw_pvalue(r1.resid.to_numpy(), X1.to_numpy(), cfg["extension"]["durbin_watson_sims"], rng) - dg.loc[a, "DW_pvalue"]),
                   "ff3_coef": float(np.max(np.abs(r3.params.to_numpy() - f3.loc[a, ["Alpha", "Beta", "Size", "Value"]].to_numpy(dtype=float)))),
                   "anova_F": abs(float(r1.fvalue) - an.loc[a, "F_stat"]) if a in an.index else 0.0}
    d = pd.DataFrame(rows).T.astype(float)
    tol = cfg["checks"]["r_crosscheck_tolerance"]
    exact = ["alpha", "beta", "r2", "bp_stat", "bp_p", "dw_stat", "ff3_coef"]
    return {"n_months": int(len(m)), **{f"max_{c}": float(d[c].max()) for c in d.columns},
            "passes_exact": bool((d[exact].max() <= tol).all()), "anova_F_passes": bool(d["anova_F"].max() <= 1e-6 * 100),
            "dw_p_max_diff": float(d["dw_p"].max()), "tolerance": tol,
            "r_bp_rejections": int((dg["BP_pvalue"] < cfg["model"]["alpha_level"]).sum()),
            "r_dw_rejections": int((dg["DW_pvalue"] < cfg["model"]["alpha_level"]).sum())}
