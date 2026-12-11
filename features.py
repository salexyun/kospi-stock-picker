"""Transform step: one combined table (Ticker x Date) with features, dummies and targets.

Feature groups (see README for descriptions):
  GROWTH       past returns over several horizons
  TECHNICAL    indicators computed in pandas (no TA-Lib dependency)
  FLOWS        Korean investor flows (foreign / institutional / retail) from Naver
  MARKET       Korean and global market series, lagged when they close after Seoul
  MACRO        US and Korean rates from FRED, lagged by their publication delay
  RANKS        cross-sectional ranks of key features within each day
  CATEGORICAL  calendar, ticker and binned features, one-hot encoded into DUMMIES
"""
import numpy as np
import pandas as pd

from config import HORIZON, PROCESSED, START
from data import MARKET

TARGET = f"is_outperform_{HORIZON}d_future"  # beats KOSPI over the next HORIZON days
FUTURE = f"growth_future_{HORIZON}d"
EXCESS = f"excess_growth_future_{HORIZON}d"
TO_PREDICT = [TARGET, f"is_positive_growth_{HORIZON}d_future", FUTURE, EXCESS]
GROWTH_PERIODS = [1, 3, 5, 10, 20, 60, 120, 252]
SAME_DAY = {"^KS11", "^KQ11", "^N225"}  # close before or with the Seoul close (15:30 KST)
SPLITS = {"train": "2018-12-31", "validation": "2021-12-31"}  # test: 2022 onwards


# ---------- per-ticker technical indicators ----------

def _rsi(close, n=14):
    delta = close.diff()
    gain, loss = delta.clip(lower=0).ewm(alpha=1 / n).mean(), (-delta.clip(upper=0)).ewm(alpha=1 / n).mean()
    return 100 - 100 / (1 + gain / loss)


def technical(g):
    """Price and volume features for one ticker's rows (sorted by Date)."""
    c, h, l, v = g.Close, g.High, g.Low, g.Volume
    ret = c.pct_change()
    out = {f"growth_{p}d": c / c.shift(p) for p in GROWTH_PERIODS}
    sma10, sma20, sma50, sma200 = (c.rolling(n).mean() for n in (10, 20, 50, 200))
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    ema12, ema26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    macd = ema12 - ema26
    std20 = c.rolling(20).std()
    low14, high14 = l.rolling(14).min(), h.rolling(14).max()
    stoch_k = 100 * (c - low14) / (high14 - low14)
    typical = (h + l + c) / 3
    money = typical * v
    mf_up = money.where(typical > typical.shift(), 0).rolling(14).sum()
    mf_down = money.where(typical < typical.shift(), 0).rolling(14).sum()
    obv = (np.sign(ret).fillna(0) * v).cumsum()
    out |= {
        "sma10_rel": c / sma10, "sma20_rel": c / sma20, "sma50_rel": c / sma50, "sma200_rel": c / sma200,
        "growing_moving_average": (sma10 > sma20).astype(int),
        "high_minus_low_relative": (h - l) / c,
        "volatility": ret.rolling(30).std() * np.sqrt(252),
        "volatility_ratio": ret.rolling(10).std() / ret.rolling(60).std(),
        "ln_volume": np.log(v + 1),
        "volume_ratio_20d": v / v.rolling(20).mean(),
        "rsi": _rsi(c),
        "macd": macd / c, "macdsignal": macd.ewm(span=9).mean() / c, "macdhist": (macd - macd.ewm(span=9).mean()) / c,
        "bb_pctb": (c - (sma20 - 2 * std20)) / (4 * std20),
        "natr": 100 * atr / c,
        "cci": (typical - typical.rolling(20).mean()) / (0.015 * typical.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)),
        "willr": -100 * (high14 - c) / (high14 - low14),
        "stoch_k": stoch_k, "stoch_d": stoch_k.rolling(3).mean(),
        "mfi": 100 - 100 / (1 + mf_up / mf_down),
        "obv_change_20d": (obv - obv.shift(20)) / v.rolling(20).sum(),
        "dist_52w_high": c / h.rolling(252).max(), "dist_52w_low": c / l.rolling(252).min(),
        "limit_move": (ret.abs() > 0.29).astype(int),  # KRX daily price limit is +-30%
        FUTURE: c.shift(-HORIZON) / c,
    }
    return pd.DataFrame(out, index=g.index)


def flow_features(g):
    """Investor-flow features for one ticker. Net buying is normalised by volume, so it is split-invariant."""
    vol = g.naver_volume.replace(0, np.nan)
    out = {}
    for who in ("foreign", "institution", "retail"):
        net = g[f"{who}_net"]
        out[f"{who}_net_ratio_1d"] = net / vol
        for n in (5, 20, 60):
            out[f"{who}_net_ratio_{n}d"] = net.rolling(n).sum() / vol.rolling(n).sum()
    buying = (g.foreign_net > 0).astype(int)
    out |= {
        "foreign_hold": g.foreign_hold,
        **{f"foreign_hold_change_{n}d": g.foreign_hold - g.foreign_hold.shift(n) for n in (5, 20, 60)},
        "foreign_buy_streak": buying.groupby((buying != buying.shift()).cumsum()).cumcount().add(1) * np.where(buying, 1, -1),
        "smart_money_buy": ((g.foreign_net > 0) & (g.institution_net > 0)).astype(int),
    }
    return pd.DataFrame(out, index=g.index)


# ---------- market and macro ----------

def market_features(market):
    """Growth of each market series; non-Korean series are lagged one trading day (they close after Seoul)."""
    wide = market.pivot(index="Date", columns="Symbol", values="Close").ffill()
    frames = []
    for sym, name in MARKET.items():
        s = wide[sym]
        f = pd.DataFrame({f"growth_{name}_{p}d": s / s.shift(p) for p in (1, 5, 20, 60)})
        if sym in ("^VIX", "^TNX"):
            f[name] = s  # levels matter for these
        frames.append(f if sym in SAME_DAY else f.shift(1))
    out = pd.concat(frames, axis=1)
    kospi = wide["^KS11"]
    out["kospi_above_sma200"] = (kospi > kospi.rolling(200).mean()).astype(int)
    out["kospi_volatility_20d"] = kospi.pct_change().rolling(20).std() * np.sqrt(252)
    return out.reset_index()


def macro_features(fred):
    """Daily rates lag one day; monthly series lag by their publication delay."""
    f = fred.set_index("Date").sort_index()
    daily = f[["dgs10", "dgs2"]].shift(1, freq="D")
    monthly = pd.concat([f[["fedfunds"]].dropna().shift(1, freq="MS"),
                         f[["kr_10y", "kr_3m"]].dropna().shift(2, freq="MS")], axis=1)
    out = pd.concat([daily, monthly], axis=1).sort_index().ffill()
    out["us_curve"] = out.dgs10 - out.dgs2
    out["kr_curve"] = out.kr_10y - out.kr_3m
    out["kr_us_spread"] = out.kr_10y - out.dgs10
    return out.rename_axis("Date").reset_index()


# ---------- assembly ----------

RANKED = ["growth_5d", "growth_20d", "growth_60d", "foreign_net_ratio_20d", "institution_net_ratio_20d", "volatility", "volume_ratio_20d"]


def _bins(df):
    """Binned versions of numeric features (each set is one-hot encoded)."""
    return {
        "rsi_bin": pd.cut(df.rsi, [0, 30, 70, 100], labels=["oversold", "neutral", "overbought"]),
        "vol_regime": pd.cut(df.kospi_volatility_20d, [0, 0.12, 0.2, 0.3, 10], labels=["calm", "normal", "elevated", "stress"]),
        "foreign_flow_bin": pd.qcut(df.foreign_net_ratio_20d, 5, labels=[f"q{i}" for i in range(1, 6)]),
        "pos_52w": pd.cut(df.dist_52w_high, [0, 0.6, 0.8, 0.95, 10], labels=["deep", "below", "near", "at_high"]),
        "kospi_regime": np.where(df.kospi_above_sma200 == 1, "bull", "bear"),
    }


def build(raw):
    """Combines raw sources into one dataset and saves it to data/processed/dataset.parquet."""
    prices = raw["prices"].query("Volume > 0").sort_values(["Ticker", "Date"]).reset_index(drop=True)
    tech = prices.groupby("Ticker", group_keys=False)[["Close", "High", "Low", "Volume"]].apply(technical)
    df = pd.concat([prices, tech], axis=1)

    flows = raw["flows"].astype({"Date": prices.Date.dtype}).sort_values(["Ticker", "Date"]).reset_index(drop=True)
    flows = pd.concat([flows[["Ticker", "Date"]], flows.groupby("Ticker", group_keys=False).apply(flow_features, include_groups=False)], axis=1)
    df = df.merge(flows, on=["Ticker", "Date"], how="left")

    ns = lambda d: d.assign(Date=d.Date.astype("datetime64[ns]"))  # sources differ in datetime resolution
    df = ns(df).sort_values("Date")
    df = pd.merge_asof(df, ns(market_features(raw["market"])).sort_values("Date"), on="Date")
    df = pd.merge_asof(df, ns(macro_features(raw["fred"])), on="Date")
    df = df[df.Date >= START].reset_index(drop=True)

    kospi_future = ns(raw["market"].query("Symbol == '^KS11'")).set_index("Date").Close
    kospi_future = (kospi_future.shift(-HORIZON) / kospi_future).rename("kospi_future")
    df = df.merge(kospi_future, left_on="Date", right_index=True, how="left")
    df[EXCESS] = df[FUTURE] - df.kospi_future
    df[f"is_positive_growth_{HORIZON}d_future"] = (df[FUTURE] > 1).astype(int)
    df[TARGET] = (df[EXCESS] > 0).astype(int)

    for col in RANKED:
        df[f"rank_{col}"] = df.groupby("Date")[col].rank(pct=True)
    df = df.assign(**_bins(df),
                   Month=df.Date.dt.month_name(), Weekday=df.Date.dt.day_name(),
                   month_wom=df.Date.dt.month_name() + "_w" + ((df.Date.dt.day - 1) // 7 + 1).astype(str))
    df["split"] = np.select([df.Date <= SPLITS["train"], df.Date <= SPLITS["validation"]], ["train", "validation"], "test")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    floats = df.select_dtypes("float64").columns
    df[floats] = df[floats].astype("float32")  # halves the file; plenty of precision for features
    df.to_parquet(PROCESSED / "dataset.parquet", index=False, compression="zstd")
    return df


CATEGORICAL = ["Month", "Weekday", "month_wom", "rsi_bin", "vol_regime", "foreign_flow_bin", "pos_52w", "kospi_regime"]
NON_FEATURES = {"Date", "Ticker", "Open", "High", "Low", "Close", "Volume", "split", "kospi_future", "naver_volume",
                "foreign_net", "institution_net", "retail_net", *TO_PREDICT, *CATEGORICAL}


def feature_sets(df):
    """Returns (NUMERICAL, DUMMIES-encoded frame). Dummies are built on the fly to keep the stored file small."""
    numerical = [c for c in df.columns if c not in NON_FEATURES and pd.api.types.is_numeric_dtype(df[c])]
    dummies = pd.get_dummies(df[CATEGORICAL].astype(str), dtype="int8")
    return numerical, dummies


def load():
    return pd.read_parquet(PROCESSED / "dataset.parquet")
