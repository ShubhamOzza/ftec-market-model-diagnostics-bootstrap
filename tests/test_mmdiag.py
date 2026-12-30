"""Closed forms, test calibration, the R cross-check and the document sync checks."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from mmdiag import models
from mmdiag.config import ROOT, load_config

CFG = load_config()


def _toy(alpha=0.002, beta=1.3, T=240, seed=1, sd=0.02):
    rng = np.random.default_rng(seed)
    mkt = rng.normal(0.008, 0.045, T)
    rf = np.full(T, 0.001)
    r = rf + alpha + beta * mkt + rng.normal(0, sd, T)
    idx = pd.period_range("1990-01", periods=T, freq="M")
    return pd.DataFrame({"A": r, "RF": rf, "MKT_TR": mkt + rf, "MKT_PRICE": mkt + rf}, index=idx)


def test_ols_recovers_alpha_and_beta():
    r = models.fit(_toy(), "A")
    assert abs(r.params.iloc[1] - 1.3) < 3 * r.bse.iloc[1]
    assert abs(r.params.iloc[0] - 0.002) < 3 * r.bse.iloc[0]


def test_anova_matches_statsmodels_and_F_is_t_squared():
    r = models.fit(_toy(), "A")
    a = models.anova(r)
    assert a["F"] == pytest.approx(r.fvalue)
    assert a["r2"] == pytest.approx(r.rsquared)
    assert a["F"] == pytest.approx(r.tvalues.iloc[1] ** 2)


def test_vectorised_bootstrap_ols_matches_lstsq():
    p = _toy(T=60)
    y, x = models.excess(p, "A").to_numpy(), (p["MKT_TR"] - p["RF"]).to_numpy()
    idx = np.random.default_rng(3).integers(0, 60, (4, 60))
    ab = models._ols_ab(y, x, idx)
    for k in range(4):
        X = np.column_stack([np.ones(60), x[idx[k]]])
        assert np.allclose(ab[k], np.linalg.lstsq(X, y[idx[k]], rcond=None)[0])


def test_simulated_durbin_watson_pvalue_is_uniform_under_the_null():
    # with normal, independent errors the p-value should reject about 5% of the time
    rng = np.random.default_rng(7)
    rej = 0
    for s in range(200):
        r = models.fit(_toy(T=60, seed=100 + s), "A")
        rej += models.dw_pvalue(r.resid.to_numpy(), r.model.exog, 2000, rng) < 0.05
    assert 2 <= rej <= 20


def test_chow_detects_a_beta_break_and_not_a_non_break():
    a, b = _toy(beta=0.5, seed=2, T=60), _toy(beta=1.5, seed=3, T=60)
    c = _toy(beta=0.5, seed=4, T=60)
    assert models.chow(a, b, "A")["p"] < 0.01
    assert models.chow(a, c, "A")["p"] > 0.01


def test_count_vs_luck():
    pv = pd.Series([0.5] * 19 + [0.01], index=[f"a{i}" for i in range(20)])
    c = models.count_vs_luck(pv, 0.05)
    assert c["n_reject"] == 1 and c["rejected"] == ["a19"] and c["expected"] == pytest.approx(1.0)
    assert 0.5 < c["binomial_p"] < 0.7          # P(X >= 1) for Binomial(20, 0.05) = 0.64


def test_newey_west_lag_rule():
    assert models.newey_west_lags(60, "auto") == 3
    assert models.newey_west_lags(60, 5) == 5


def test_r_crosscheck_reproduces_first_version():
    res = models.r_crosscheck(ROOT, CFG, np.random.default_rng(0))
    assert res["passes_exact"] and res["anova_F_passes"], res
    assert res["dw_p_max_diff"] < 0.02


def test_results_shape_and_claims():
    r = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
    assert r["profile"]["main"]["n_months"] == 60 and r["profile"]["main"]["n_missing"] == 0
    assert r["profile"]["earlier"]["n_months"] == 60
    assert set(r["claims"]) == set(CFG["claims"])
    assert all(isinstance(c["holds"], bool) for c in r["claims"].values())
    assert r["market_model"]["F_equals_t_squared"]
    # the spread of a 10-draw average should be about 1/sqrt(10) of the bootstrap standard error
    b = r["bootstrap"]
    assert abs(b["median_mc_sd_over_se"] - b["theory_mc_sd_over_se"]) < 0.05


@pytest.mark.parametrize("tool", ["render.py", "make_notebook.py"])
def test_documents_in_sync(tool):
    out = subprocess.run([sys.executable, str(ROOT / "tools" / tool), "--check"], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
