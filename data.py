"""Download step: universe, prices, investor flows, market and macro series.

Sources
  - Naver Finance mobile API: KOSPI market-cap ranking (universe) and daily investor
    flows per stock (foreign / institutional / retail net buying, foreign ownership).
  - Yahoo Finance: adjusted daily OHLCV for each stock (.KS) and global market series.
  - FRED: US and Korean interest rates.

Everything is cached under data/raw and updated incrementally: each run fetches only
the days after the last cached date.
"""
from concurrent.futures import ThreadPoolExecutor
from io import StringIO

import pandas as pd
import requests
import yfinance as yf
from requests.adapters import HTTPAdapter, Retry

from config import N_TICKERS, RAW, START

NAVER = "https://m.stock.naver.com/api"
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "Mozilla/5.0"
SESSION.mount("https://", HTTPAdapter(max_retries=Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504]),
                                      pool_maxsize=16))
MARKET = {"^KS11": "kospi", "^KQ11": "kosdaq", "^GSPC": "snp500", "^SOX": "sox", "^VIX": "vix",
          "KRW=X": "usdkrw", "^TNX": "us10y", "CL=F": "oil", "GC=F": "gold", "^N225": "nikkei", "000001.SS": "shanghai"}
BENCHMARK = "069500.KS"  # KODEX 200 ETF: investable KOSPI 200 with dividends
FRED = {"FEDFUNDS": "fedfunds", "DGS10": "dgs10", "DGS2": "dgs2", "IRLTLT01KRM156N": "kr_10y", "IR3TIB01KRM156N": "kr_3m"}


def _get(url, **params):
    r = SESSION.get(url, params=params, timeout=60)
    r.raise_for_status()
    return r.json()


def _num(s):
    return pd.to_numeric(s.astype(str).str.replace(r"[,%+]", "", regex=True), errors="coerce")


def universe(refresh=False):
    """Top N_TICKERS KOSPI common stocks by market cap (frozen after the first run for reproducibility)."""
    path = RAW / "universe.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, dtype={"ticker": str})
    rows = [s for page in range(1, 6) for s in _get(f"{NAVER}/stocks/marketValue/KOSPI", page=page, pageSize=100)["stocks"]]
    df = pd.DataFrame({"ticker": [s["itemCode"] for s in rows], "name": [s["stockName"] for s in rows],
                       "kind": [s["stockEndType"] for s in rows], "market_cap": [int(s["marketValueRaw"]) for s in rows]})
    # common stocks only: preferred shares end in a non-zero digit (005935), ETFs/REITs are another kind
    df = df[(df.kind == "stock") & df.ticker.str.endswith("0")].head(N_TICKERS).drop(columns="kind")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def _flows_page(ticker, bizdate=None):
    params = {"pageSize": 60} | ({"bizdate": bizdate} if bizdate else {})
    return _get(f"{NAVER}/stock/{ticker}/trend", **params)


def flows(ticker):
    """Daily investor flows for one stock, fetched backwards page by page until the cache or START is reached."""
    path = RAW / "flows" / f"{ticker}.parquet"
    cached = pd.read_parquet(path) if path.exists() else None
    stop = cached.Date.max() if cached is not None else pd.Timestamp(START)
    rows, bizdate = [], None
    while page := _flows_page(ticker, bizdate):
        rows += page
        bizdate = page[-1]["bizdate"]
        if pd.Timestamp(bizdate) <= stop or len(page) < 60:
            break
    new = pd.DataFrame(rows)
    if not new.empty:
        new = pd.DataFrame({
            "Date": pd.to_datetime(new.bizdate),
            "foreign_net": _num(new.foreignerPureBuyQuant),
            "institution_net": _num(new.organPureBuyQuant),
            "retail_net": _num(new.individualPureBuyQuant),
            "foreign_hold": _num(new.foreignerHoldRatio),
            "naver_volume": _num(new.accumulatedTradingVolume),
        })
    df = pd.concat([cached, new]).drop_duplicates("Date", keep="last").sort_values("Date")
    df = df[df.Date >= START].assign(Ticker=ticker)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def all_flows(tickers, workers=8):
    with ThreadPoolExecutor(workers) as pool:
        return pd.concat(pool.map(flows, tickers), ignore_index=True)


def _yf_incremental(path, symbols, start=START):
    """Downloads Yahoo series after the cached last date (minus a week to pick up revisions)."""
    cached = pd.read_parquet(path) if path.exists() else None
    if cached is not None and set(symbols) - set(cached.Symbol):  # new symbols need their full history
        cached = None
    since = (cached.Date.max() - pd.Timedelta(days=7)).strftime("%Y-%m-%d") if cached is not None else start
    raw = yf.download(symbols, start=since, auto_adjust=True, progress=False, threads=True)
    new = raw.stack(level=1, future_stack=True).rename_axis(["Date", "Symbol"]).reset_index().dropna(subset=["Close"])
    df = pd.concat([cached, new]).drop_duplicates(["Date", "Symbol"], keep="last").sort_values(["Symbol", "Date"])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def prices(tickers):
    df = _yf_incremental(RAW / "prices.parquet", [f"{t}.KS" for t in tickers])
    return df.assign(Ticker=df.Symbol.str[:6]).drop(columns="Symbol")


def market():
    return _yf_incremental(RAW / "market.parquet", [*MARKET, BENCHMARK], start="2005-01-01")


def fred():
    """Small series: always re-downloaded in full."""
    # FRED rejects browser-like user agents, so it gets a plain request
    frames = [pd.read_csv(StringIO(requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv",
                                                params={"id": sid}, timeout=60).text),
                          parse_dates=[0], index_col=0, na_values=".").set_axis([name], axis=1)
              for sid, name in FRED.items()]
    df = pd.concat(frames, axis=1).loc[lambda d: d.index >= "2004"].rename_axis("Date").reset_index()
    df.to_parquet(RAW / "fred.parquet", index=False)
    return df


def update_all():
    tickers = universe().ticker.tolist()
    return {"prices": prices(tickers), "flows": all_flows(tickers), "market": market(), "fred": fred()}


def market_cached():
    """Market series from the cache, downloaded if missing (small: used for benchmarks in the file regime)."""
    path = RAW / "market.parquet"
    return pd.read_parquet(path) if path.exists() else market()


def load_raw():
    """Cached raw data without any network calls."""
    return {"prices": pd.read_parquet(RAW / "prices.parquet").assign(Ticker=lambda d: d.Symbol.str[:6]).drop(columns="Symbol"),
            "flows": pd.concat([pd.read_parquet(RAW / "flows" / f"{t}.parquet") for t in universe().ticker], ignore_index=True),
            "market": pd.read_parquet(RAW / "market.parquet"),
            "fred": pd.read_parquet(RAW / "fred.parquet")}


if __name__ == "__main__":
    for name, df in update_all().items():
        print(f"{name}: {len(df):,} rows, {df.Date.min():%Y-%m-%d} .. {df.Date.max():%Y-%m-%d}")
