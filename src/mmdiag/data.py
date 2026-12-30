"""Downloads, caching and the monthly panel.

Prices come from Yahoo Finance (monthly bars, adjusted for splits and dividends) and the factors from Ken French's
data library. Both are cached in data/ (not in git) with the retrieval time, so a rerun uses the same numbers.
"""
from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from datetime import datetime, timezone

import pandas as pd

from .config import ROOT

DATA = ROOT / "data"


def _download(url: str, dest) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib (course project)"})
    with urllib.request.urlopen(req, timeout=120) as r:
        dest.write_bytes(r.read())


def _french_lines(cfg: dict, key: str) -> list[str]:
    name = cfg["data"]["french_files"][key]
    path = DATA / name
    if cfg["data"].get("refresh") or not path.exists():
        _download(cfg["data"]["french_url"] + name, path)
    zf = zipfile.ZipFile(path)
    return zf.read(zf.namelist()[0]).decode("latin1").splitlines()


def french_vintage(cfg: dict, key: str) -> str:
    """The file's first line, e.g. 'This file was created using the 202610 CRSP database.'"""
    return _french_lines(cfg, key)[0].strip()


def french(cfg: dict, key: str) -> pd.DataFrame:
    """The first monthly table of a French CSV, in decimals, indexed by month.

    Each file starts with notes, then a header line beginning with a comma, then rows keyed yyyymm. Reading stops at
    the first row whose key is not a six-digit month, which skips the annual table further down.
    """
    lines = _french_lines(cfg, key)
    start = next(i for i, l in enumerate(lines) if l.startswith(","))
    rows = []
    for line in lines[start + 1:]:
        k = line.split(",")[0].strip()
        if not (len(k) == 6 and k.isdigit()):
            break
        rows.append(line)
    df = pd.read_csv(io.StringIO(lines[start] + "\n" + "\n".join(rows)), index_col=0, skipinitialspace=True)
    df.index = pd.PeriodIndex(df.index.astype(str), freq="M")
    df.columns = [c.strip() for c in df.columns]
    return df.astype(float) / 100.0


def _first_price_month(period: dict) -> pd.Period:
    return pd.Period(period["start"], freq="M") - 1


def yahoo_monthly(cfg: dict, name: str) -> tuple[pd.DataFrame, dict]:
    """Month-end adjusted closes for the universe and both market indices over one period, cached in data/."""
    period = cfg["periods"][name]
    path, meta_path = DATA / f"prices_{name}.csv", DATA / f"prices_{name}.json"
    tickers = list(cfg["universe"]) + [cfg["market"]["price_index"], cfg["market"]["total_return_index"]]
    if cfg["data"].get("refresh") or not path.exists():
        import yfinance as yf
        first = _first_price_month(period)
        last = pd.Period(period["end"], freq="M")
        raw = yf.download(tickers, start=first.start_time.strftime("%Y-%m-%d"),
                          end=(last + 1).start_time.strftime("%Y-%m-%d"), interval="1mo", auto_adjust=True,
                          progress=False)["Close"]
        DATA.mkdir(parents=True, exist_ok=True)
        raw[tickers].to_csv(path)
        meta_path.write_text(json.dumps({"source": cfg["data"]["source_prices"],
                                         "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                                        indent=1), encoding="utf-8")
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    prices.index = prices.index.to_period("M")
    return prices, json.loads(meta_path.read_text(encoding="utf-8"))


def panel(cfg: dict, name: str) -> tuple[pd.DataFrame, dict]:
    """One row per month: each asset's simple return, both index returns and the French factors (decimals).

    Returns are p_t / p_{t-1} - 1 on adjusted closes. The panel keeps the months of the period only and fails
    loudly if any asset or factor is missing in one of them.
    """
    period = cfg["periods"][name]
    prices, meta = yahoo_monthly(cfg, name)
    rets = prices.pct_change(fill_method=None).iloc[1:]
    mk = cfg["market"]
    rets = rets.rename(columns={mk["price_index"]: "MKT_PRICE", mk["total_return_index"]: "MKT_TR"})
    keys = list(cfg["data"]["french_files"])
    fac = french(cfg, keys[0])
    for k in keys[1:]:
        fac = fac.join(french(cfg, k), how="left", rsuffix=f"_{k}")
    months = pd.period_range(period["start"], period["end"], freq="M")
    out = rets.reindex(months).join(fac.reindex(months))
    missing = out.columns[out.isna().any()].tolist()
    if missing:
        raise ValueError(f"missing values in {name} period for {missing}")
    meta = {**meta, **{f"french_{k}": french_vintage(cfg, k) for k in keys},
            "first_price_month": str(prices.index[0]), "last_price_month": str(prices.index[-1])}
    return out, meta


def profile(p: pd.DataFrame, cfg: dict) -> dict:
    """Size, span and a few sanity numbers of one panel."""
    assets = list(cfg["universe"])
    return {"n_months": int(len(p)), "first_month": str(p.index[0]), "last_month": str(p.index[-1]),
            "n_assets": len(assets), "n_missing": int(p.isna().sum().sum()),
            "largest_abs_return": float(p[assets].abs().max().max()),
            "largest_abs_return_asset": str(p[assets].abs().max().idxmax()),
            "mean_rf_annual": float(12 * p["RF"].mean()),
            "mean_dividend_gap_monthly": float((p["MKT_TR"] - p["MKT_PRICE"]).mean())}
