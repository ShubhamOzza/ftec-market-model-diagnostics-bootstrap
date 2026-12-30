"""Run every step and write reports/results.json, the CSV tables and the figures.

    python -m mmdiag.run_all            (from src/; downloads into data/ on the first run)
    python -m mmdiag.run_all --refresh  re-download prices and factors
"""
from __future__ import annotations

import argparse
import json
import shutil
import time

import numpy as np
import pandas as pd
from scipy import stats

from . import data, figures, models
from .config import ROOT, load_config, path

TESTS = {"bp": "Breusch-Pagan", "white": "White", "dw": "Durbin-Watson", "bg": "Breusch-Godfrey (12)",
         "jb": "Jarque-Bera", "reset": "RESET"}


def f(x, spec):
    return format(x, spec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_config()
    if args.refresh:
        cfg["data"]["refresh"] = True
    level, dpi = cfg["model"]["alpha_level"], cfg["figures"]["dpi"]
    assets, mt = list(cfg["universe"]), cfg["matrix_tickers"]
    rng_dw = np.random.default_rng(cfg["bootstrap"]["seed"] + 1)

    pm, meta = data.panel(cfg, "main")
    pe, meta_e = data.panel(cfg, "earlier")
    res = {"snapshot": {"main": meta, "earlier": meta_e},
           "profile": {"main": data.profile(pm, cfg), "earlier": data.profile(pe, cfg)},
           "r_crosscheck": models.r_crosscheck(ROOT, cfg, np.random.default_rng(cfg["bootstrap"]["seed"] + 2))}

    # ---- step 1 and 2: market model and ANOVA ----
    fits = {a: models.fit(pm, a) for a in assets}
    fits_price = {a: models.fit(pm, a, market="price") for a in assets}
    mm = pd.DataFrame({a: {"alpha": r.params.iloc[0], "beta": r.params.iloc[1], "alpha_t": r.tvalues.iloc[0],
                           "beta_t": r.tvalues.iloc[1], "beta_se": r.bse.iloc[1], **models.anova(r),
                           "alpha_price_index": fits_price[a].params.iloc[0]} for a, r in fits.items()}).T
    mm.to_csv(path("reports/market_model_all20.csv"))
    an_ok = all(abs(fits[a].fvalue - fits[a].tvalues.iloc[1] ** 2) < 1e-8 * fits[a].fvalue for a in assets)
    res["market_model"] = {
        "beta_min": float(mm["beta"].min()), "beta_min_asset": mm["beta"].idxmin(), "beta_max": float(mm["beta"].max()),
        "beta_max_asset": mm["beta"].idxmax(), "r2_min": float(mm["r2"].min()), "r2_min_asset": mm["r2"].idxmin(),
        "r2_max": float(mm["r2"].max()), "r2_max_asset": mm["r2"].idxmax(), "r2_median": float(mm["r2"].median()),
        "adj_r2_median": float(mm["adj_r2"].median()),
        "n_F_significant": int((mm["F_p"] < level).sum()), "F_not_significant": mm.index[mm["F_p"] >= level].tolist(),
        "F_equals_t_squared": bool(an_ok), "n_alpha_significant": int((mm["alpha_t"].abs() > stats.t.ppf(1 - level / 2, int(fits[assets[0]].df_resid))).sum()),
        "dividend_shift_median": float((mm["alpha_price_index"] - mm["alpha"]).median()),
        "by_asset": {a: {k: float(mm.loc[a, k]) for k in ("alpha", "beta", "r2", "F", "F_p", "adj_r2")} for a in assets}}

    # ---- step 3: diagnostics, all lecture tests ----
    dg = pd.DataFrame({a: models.diagnostics(fits[a], cfg, rng_dw) for a in assets}).T
    dg.to_csv(path("reports/diagnostics_all20.csv"))
    pv = dg[[f"{k}_p" for k in TESTS]].rename(columns={f"{k}_p": v for k, v in TESTS.items()}).astype(float)
    res["diagnostics"] = {k: models.count_vs_luck(dg[f"{k}_p"].astype(float), level) for k in TESTS}
    res["diagnostics"]["median_lag1_corr"] = float(dg["resid_lag1_corr"].median())
    res["diagnostics"]["max_kurtosis_asset"] = str(dg["resid_excess_kurtosis"].astype(float).idxmax())
    res["diagnostics"]["max_kurtosis"] = float(dg["resid_excess_kurtosis"].astype(float).max())
    res["diagnostics"]["by_asset"] = {a: {k: float(dg.loc[a, k]) for k in ("resid_skew", "resid_excess_kurtosis", "jb_p", "bp_p", "white_p")}
                                      for a in assets}
    any_rej = (pv < level).any(axis=1)
    res["diagnostics"]["n_assets_any_rejection"] = int(any_rej.sum())
    # if all 6 tests were independent and every assumption held, P(no rejection) = 0.95^6
    res["diagnostics"]["expected_any_rejection_if_independent"] = float(len(assets) * (1 - (1 - level) ** len(TESTS)))

    # ---- remedies ----
    rem = pd.DataFrame({a: models.remedies(pm, a, cfg) for a in assets}).T.astype(float)
    rem.to_csv(path("reports/remedies_all20.csv"))
    tcrit = stats.t.ppf(1 - level / 2, int(fits[assets[0]].df_resid))
    verdict = lambda t: np.sign(t) * (np.abs(t) > tcrit)  # noqa: E731
    changed = {k: rem.index[verdict(rem["alpha_t_ols"]) != verdict(rem[f"alpha_t_{k}"])].tolist() for k in ("hc3", "nw")}
    res["remedies"] = {"median_beta_se_ratio_hc3": float((rem["beta_se_hc3"] / rem["beta_se_ols"]).median()),
                       "median_beta_se_ratio_nw": float((rem["beta_se_nw"] / rem["beta_se_ols"]).median()),
                       "max_beta_se_ratio_hc3": float((rem["beta_se_hc3"] / rem["beta_se_ols"]).max()),
                       "max_beta_se_ratio_hc3_asset": str((rem["beta_se_hc3"] / rem["beta_se_ols"]).idxmax()),
                       "alpha_changed_hc3": changed["hc3"], "alpha_changed_nw": changed["nw"],
                       "n_alpha_changed": len(set(changed["hc3"]) | set(changed["nw"])),
                       "newey_west_lags": models.newey_west_lags(len(pm), cfg["extension"]["newey_west_lags"])}

    # ---- step 4: bootstraps ----
    rng_home = np.random.default_rng(cfg["bootstrap"]["homework_seed"])
    rng_full = np.random.default_rng(cfg["bootstrap"]["seed"])
    bs = {a: models.bootstraps(pm, a, cfg, rng_home, rng_full) for a in assets}
    bdf = pd.DataFrame({a: {k: v for k, v in b.items() if k != "mc_draws_beta"} for a, b in bs.items()}).T.astype(float)
    bdf["ols_beta"], bdf["ols_beta_se"] = mm["beta"].astype(float), mm["beta_se"].astype(float)
    bdf.to_csv(path("reports/bootstrap_all20.csv"))
    ratio = bdf["full_beta_se"] / bdf["ols_beta_se"]
    outside = (bdf["home_beta"] < bdf["mc_10avg_beta_lo"]) | (bdf["home_beta"] > bdf["mc_10avg_beta_hi"])
    res["bootstrap"] = {"median_se_ratio": float(ratio.median()), "min_se_ratio": float(ratio.min()),
                        "min_se_ratio_asset": str(ratio.idxmin()), "max_se_ratio": float(ratio.max()),
                        "max_se_ratio_asset": str(ratio.idxmax()),
                        "median_abs_home_minus_ols_beta": float((bdf["home_beta"] - bdf["ols_beta"]).abs().median()),
                        "max_abs_home_minus_ols_beta": float((bdf["home_beta"] - bdf["ols_beta"]).abs().max()),
                        "max_abs_home_minus_ols_asset": str((bdf["home_beta"] - bdf["ols_beta"]).abs().idxmax()),
                        "median_mc_sd_over_se": float((bdf["mc_sd_of_10avg_beta"] / bdf["full_beta_se"]).median()),
                        "theory_mc_sd_over_se": float(1 / np.sqrt(cfg["bootstrap"]["homework_iterations"])),
                        "median_mc_sd_beta": float(bdf["mc_sd_of_10avg_beta"].median()),
                        "n_home_outside_mc95": int(outside.sum()), "home_outside_mc95": outside[outside].index.tolist()}

    # ---- step 5: three-factor model ----
    f3 = {a: models.fit(pm, a, model="ff3") for a in assets}
    f3df = pd.DataFrame({a: {"alpha": r.params.iloc[0], "beta": r.params.iloc[1], "size": r.params.iloc[2],
                             "value": r.params.iloc[3], "size_t": r.tvalues.iloc[2], "value_t": r.tvalues.iloc[3],
                             "adj_r2": r.rsquared_adj} for a, r in f3.items()}).T.astype(float)
    f3df.to_csv(path("reports/ff3_all20.csv"))
    res["ff3"] = {"adj_r2_median": float(f3df["adj_r2"].median()),
                  "n_size_significant": int((f3df["size_t"].abs() > stats.t.ppf(1 - level / 2, int(f3[assets[0]].df_resid))).sum()),
                  "n_value_significant": int((f3df["value_t"].abs() > stats.t.ppf(1 - level / 2, int(f3[assets[0]].df_resid))).sum()),
                  "by_asset": {a: {k: float(f3df.loc[a, k]) for k in f3df.columns} for a in assets}}

    # ---- extension: Chow test and beta stability ----
    ch = pd.DataFrame({a: models.chow(pe, pm, a) for a in assets}).T.astype(float)
    ch.to_csv(path("reports/chow_all20.csv"))
    cm = cfg["post_hoc"]["crash_months"]
    crash = pd.period_range(cm["start"], cm["end"], freq="M")
    pe_ex = pe.drop(index=crash)
    ch_ex = pd.DataFrame({a: models.chow(pe_ex, pm, a) for a in assets}).T.astype(float)
    slope, icpt, r_val, p_val, se = stats.linregress(ch["beta_1"], ch["beta_2"])
    res["stability"] = {"chow": models.count_vs_luck(ch["p"], level), "blume_slope": float(slope), "blume_intercept": float(icpt),
                        "blume_slope_se": float(se), "blume_slope_lo": float(slope - stats.t.ppf(0.975, len(ch) - 2) * se),
                        "blume_slope_hi": float(slope + stats.t.ppf(0.975, len(ch) - 2) * se),
                        "beta_corr": float(r_val), "mean_abs_beta_change": float((ch["beta_2"] - ch["beta_1"]).abs().mean()),
                        "n_beta_closer_to_one": int(((ch["beta_2"] - 1).abs() < (ch["beta_1"] - 1).abs()).sum()),
                        "mean_beta_1": float(ch["beta_1"].mean()), "mean_beta_2": float(ch["beta_2"].mean()),
                        "by_asset": {a: {k: float(ch.loc[a, k]) for k in ("beta_1", "beta_2", "p")} for a in assets},
                        "chow_ex_crash": {**models.count_vs_luck(ch_ex["p"], level), "n_months_dropped": int(len(crash)),
                                          "by_asset": {a: {k: float(ch_ex.loc[a, k]) for k in ("beta_1", "p")} for a in assets}}}

    # ---- claims ----
    c = cfg["claims"]
    d, st = res["diagnostics"], res["stability"]
    claims = {
        "c1_bp_is_luck": {"holds": d["bp"]["binomial_p"] >= c["c1_bp_is_luck"]["binomial_p_min"], "value": f"{d['bp']['n_reject']} of 20, p = {d['bp']['binomial_p']:.2f}"},
        "c2_white_is_luck": {"holds": d["white"]["binomial_p"] >= c["c2_white_is_luck"]["binomial_p_min"], "value": f"{d['white']['n_reject']} of 20, p = {d['white']['binomial_p']:.2f}"},
        "c3_bg_is_luck": {"holds": d["bg"]["binomial_p"] >= c["c3_bg_is_luck"]["binomial_p_min"], "value": f"{d['bg']['n_reject']} of 20, p = {d['bg']['binomial_p']:.2f}"},
        "c4_reset_is_luck": {"holds": d["reset"]["binomial_p"] >= c["c4_reset_is_luck"]["binomial_p_min"], "value": f"{d['reset']['n_reject']} of 20, p = {d['reset']['binomial_p']:.2f}"},
        "c5_bootstrap_se_close": {"holds": c["c5_bootstrap_se_close"]["band"][0] <= res["bootstrap"]["median_se_ratio"] <= c["c5_bootstrap_se_close"]["band"][1],
                                  "value": f"median ratio {res['bootstrap']['median_se_ratio']:.2f}"},
        "c6_chow_unstable": {"holds": st["chow"]["binomial_p"] < c["c6_chow_unstable"]["binomial_p_max"], "value": f"{st['chow']['n_reject']} of 20, p = {st['chow']['binomial_p']:.3f}"},
        "c7_beta_toward_one": {"holds": 0 < st["blume_slope"] < 1, "value": f"slope {st['blume_slope']:.2f}"},
        "c8_ff3_explains_more": {"holds": res["ff3"]["adj_r2_median"] > res["market_model"]["adj_r2_median"],
                                 "value": f"median adjusted R2 {res['ff3']['adj_r2_median']:.2f} against {res['market_model']['adj_r2_median']:.2f}"},
    }
    for k in claims:
        claims[k]["holds"] = bool(claims[k]["holds"])
        claims[k].update(text=c[k]["text"], blind=bool(c[k]["blind"]))
    res["claims"] = claims
    res["n_claims"], res["n_claims_hold"] = len(claims), sum(x["holds"] for x in claims.values())
    res["n_blind"] = sum(x["blind"] for x in claims.values())
    res["n_blind_hold"] = sum(x["holds"] for x in claims.values() if x["blind"])

    # ---- tables ----
    T = {}
    T["matrix_2x5"] = {"columns": [""] + mt, "rows": [{"": "Alpha", **{a: f(mm.loc[a, "alpha"], ".5f") for a in mt}},
                                                     {"": "Beta", **{a: f(mm.loc[a, "beta"], ".4f") for a in mt}}]}
    T["anova"] = {"columns": ["Ticker", "SS model", "SS residual", "df", "F", "p-value", "R2"],
                  "rows": [{"Ticker": a, "SS model": f(mm.loc[a, "ss_model"], ".4f"), "SS residual": f(mm.loc[a, "ss_resid"], ".4f"),
                            "df": f"{int(mm.loc[a, 'df_model'])}, {int(mm.loc[a, 'df_resid'])}", "F": f(mm.loc[a, "F"], ".1f"),
                            "p-value": f(mm.loc[a, "F_p"], ".2g"), "R2": f(mm.loc[a, "r2"], ".2f")} for a in mt]}
    T["diag_counts"] = {"columns": ["Test", "What it checks", "Rejections at 5%", "Assets", "Expected by luck", "Binomial p"],
                        "rows": [{"Test": TESTS[k], "What it checks": w, "Rejections at 5%": d[k]["n_reject"],
                                  "Assets": ", ".join(d[k]["rejected"]) or "none", "Expected by luck": f"{d[k]['expected']:.0f}",
                                  "Binomial p": f"{d[k]['binomial_p']:.2f}"}
                                 for k, w in (("bp", "constant variance (linear in the market)"), ("white", "constant variance (any form)"),
                                              ("dw", "no first-order autocorrelation"), ("bg", "no autocorrelation up to 12 lags"),
                                              ("jb", "normal residuals"), ("reset", "linear functional form"))]}
    T["bootstrap"] = {"columns": ["Ticker", "OLS beta", "10-iteration average", "95% of 10-iteration averages", "Bootstrap s.e.", "OLS s.e.", "95% bootstrap interval"],
                      "rows": [{"Ticker": a, "OLS beta": f(bdf.loc[a, "ols_beta"], ".3f"), "10-iteration average": f(bdf.loc[a, "home_beta"], ".3f"),
                                "95% of 10-iteration averages": f"{bdf.loc[a, 'mc_10avg_beta_lo']:.3f} to {bdf.loc[a, 'mc_10avg_beta_hi']:.3f}",
                                "Bootstrap s.e.": f(bdf.loc[a, "full_beta_se"], ".3f"), "OLS s.e.": f(bdf.loc[a, "ols_beta_se"], ".3f"),
                                "95% bootstrap interval": f"{bdf.loc[a, 'full_beta_lo']:.2f} to {bdf.loc[a, 'full_beta_hi']:.2f}"} for a in mt]}
    T["matrix_4x5"] = {"columns": [""] + mt, "rows": [{"": lab, **{a: f(f3df.loc[a, col], ".4f") for a in mt}}
                                                     for lab, col in (("Alpha", "alpha"), ("Beta", "beta"), ("Size", "size"), ("Value", "value"))]}
    T["chow"] = {"columns": ["Asset", "Beta 2016-2020", "Beta 2021-2025", "Chow F", "p-value", "Verdict at 5%"],
                 "rows": [{"Asset": a, "Beta 2016-2020": f(ch.loc[a, "beta_1"], ".2f"), "Beta 2021-2025": f(ch.loc[a, "beta_2"], ".2f"),
                           "Chow F": f(ch.loc[a, "F"], ".2f"), "p-value": f(ch.loc[a, "p"], ".3f"),
                           "Verdict at 5%": "changed" if ch.loc[a, "p"] < level else "no evidence of change"} for a in assets]}
    T["claims"] = {"columns": ["Claim", "Blind?", "Result", "Holds?"],
                   "rows": [{"Claim": x["text"], "Blind?": "yes" if x["blind"] else "no (seen in the R run)", "Result": x["value"],
                             "Holds?": "yes" if x["holds"] else "no"} for x in claims.values()]}
    res["tables"] = T
    res["run_seconds"] = round(time.time() - t0, 1)
    path("reports/results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")

    # ---- figures ----
    fd = ROOT / "figures"
    fd.mkdir(exist_ok=True)
    figures.fig_residuals({a: fits[a] for a in mt}, fd / "fig1_residual_plots.png", dpi)
    figures.fig_pvalues(pv, level, fd / "fig2_diagnostic_pvalues.png", dpi)
    rng_plot = np.random.default_rng(cfg["bootstrap"]["seed"] + 3)
    rows = {}
    for a in mt:
        y, x = models.excess(pm, a).to_numpy(), (pm["MKT_TR"] - pm["RF"]).to_numpy()
        draws = models._ols_ab(y, x, rng_plot.integers(0, len(y), (cfg["bootstrap"]["full_iterations"], len(y))))[:, 1]
        rows[a] = {"draws": draws, "ols": bdf.loc[a, "ols_beta"], "home": bdf.loc[a, "home_beta"],
                   "mc_lo": bdf.loc[a, "mc_10avg_beta_lo"], "mc_hi": bdf.loc[a, "mc_10avg_beta_hi"]}
    figures.fig_bootstrap(rows, fd / "fig3_bootstrap_beta.png", dpi)
    figures.fig_beta_stability(ch, slope, icpt, level, fd / "fig4_beta_stability.png", dpi)
    figures.fig_ff3(pd.DataFrame({a: {"Beta": f3df.loc[a, "beta"], "Size": f3df.loc[a, "size"], "Value": f3df.loc[a, "value"]} for a in mt}),
                    fd / "fig5_ff3_loadings.png", dpi)
    docs = ROOT / "docs" / "figures"
    docs.mkdir(parents=True, exist_ok=True)
    for p_ in fd.glob("*.png"):
        shutil.copy(p_, docs / p_.name)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
