"""Simulation step: vectorised and exact (day-by-day) backtests, metrics vs benchmark.

Trades enter at the close of the signal day and exit HORIZON trading days later
(or earlier on a stop-loss). FEE is the round-trip cost, charged half on entry and half on exit.
"""
import numpy as np
import pandas as pd

from config import FEE, HORIZON
from data import BENCHMARK
from features import FUTURE


# ---------- vector simulations ----------

def vector(df, split="test"):
    """Lesson-style summary for every pred_* rule: one unit per signal, held HORIZON days.

    Adds per-row fields sim1_* (all signals, equal weight) and sim2_* (same, only in a KOSPI bull regime).
    """
    sub = df[(df.split == split) & df[FUTURE].notna()].copy()
    years = (sub.Date.max() - sub.Date.min()).days / 365.25
    rows = []
    for pred in [c for c in df.columns if c.startswith("pred_")]:
        for sim, mask in (("sim1", sub[pred] == 1), ("sim2", (sub[pred] == 1) & (sub.kospi_above_sma200 == 1))):
            net = (sub[FUTURE] - 1 - FEE).where(mask, 0)
            sub[f"{sim}_net_{pred}"] = net
            daily = mask.groupby(sub.Date).sum()
            capital = HORIZON * daily.quantile(0.75)  # units needed to fund 75% of days
            rows.append({"rule": pred, "sim": sim, "trades": int(mask.sum()), "hit_rate": (net[mask] > 0).mean(),
                         "avg_net_return": net[mask].mean(), "net_units": net.sum(), "capital_units": capital,
                         "CAGR": ((capital + net.sum()) / capital) ** (1 / years) - 1 if capital else np.nan})
    return pd.DataFrame(rows).set_index(["rule", "sim"]), sub


# ---------- exact simulation ----------

def exact(df, proba, k=5, threshold=0.0, stop_loss=None, regime=False, weight_by_proba=False,
          capital=100_000_000, split="test"):
    """Day-by-day portfolio with reinvestment.

    Capital is split into HORIZON overlapping sleeves: each day up to equity/HORIZON (capped by cash)
    buys the top-k stocks by `proba` above `threshold`, held HORIZON days. Options: stop-loss on the
    daily low, trading only when KOSPI is above its 200-day average, and sizing by probability.
    Returns (daily equity Series, trades DataFrame).
    """
    sub = df[df.split == split]
    close = sub.pivot(index="Date", columns="Ticker", values="Close").ffill()
    low = sub.pivot(index="Date", columns="Ticker", values="Low")
    open_ = sub.pivot(index="Date", columns="Ticker", values="Open")
    candidates = sub[sub[proba] >= threshold]
    if regime:
        candidates = candidates[candidates.kospi_above_sma200 == 1]
    picks = candidates.sort_values(proba, ascending=False).groupby("Date").head(k)
    picks = {d: g for d, g in picks.groupby("Date")}

    cash, positions, trades, equity = capital, [], [], {}
    for i, date in enumerate(close.index):
        still_open = []
        for p in positions:
            stop = p["entry"] * (1 - stop_loss) if stop_loss else None
            if stop and low.at[date, p["ticker"]] <= stop:
                price, reason = min(open_.at[date, p["ticker"]], stop), "stop"
            elif i >= p["exit_i"]:
                price, reason = close.at[date, p["ticker"]], "horizon"
            else:
                still_open.append(p)
                continue
            if np.isnan(price):  # halted: try again tomorrow
                still_open.append(p)
                continue
            cash += p["shares"] * price * (1 - FEE / 2)
            trades.append(p | {"exit_date": date, "exit": price, "reason": reason, "return": price / p["entry"] * (1 - FEE) - 1})
        positions = still_open
        value = cash + sum(p["shares"] * close.at[date, p["ticker"]] for p in positions)
        equity[date] = value

        if date in picks and i + HORIZON < len(close.index):
            g = picks[date]
            w = (g[proba] - 0.5).clip(lower=0.01) if weight_by_proba else pd.Series(1.0, index=g.index)
            budget = min(cash, value / HORIZON)
            for (_, row), weight in zip(g.iterrows(), w / w.sum()):
                amount = budget * weight
                cash -= amount
                positions.append({"ticker": row.Ticker, "entry_date": date, "entry": row.Close, "proba": row[proba],
                                  "shares": amount * (1 - FEE / 2) / row.Close, "exit_i": i + HORIZON})
    return pd.Series(equity, name="equity"), pd.DataFrame(trades)


# ---------- metrics ----------

def metrics(equity):
    r = equity.pct_change().dropna()
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    return {"CAGR": (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1,
            "volatility": r.std() * np.sqrt(252),
            "sharpe": r.mean() / r.std() * np.sqrt(252),
            "max_drawdown": (equity / equity.cummax() - 1).min(),
            "rolling_1y_median": (equity.pct_change(252)).median(),
            "rolling_1y_worst": (equity.pct_change(252)).min(),
            "final": equity.iloc[-1]}


def benchmark(market, index):
    """KODEX 200 ETF (with dividends) and the KOSPI index, rebased to the simulation dates."""
    wide = market.pivot(index="Date", columns="Symbol", values="Close")
    wide.index = wide.index.astype(index.dtype)
    wide = wide.reindex(index).ffill()
    return {"KODEX200": wide[BENCHMARK] / wide[BENCHMARK].iloc[0], "KOSPI": wide["^KS11"] / wide["^KS11"].iloc[0]}


def equal_weight(df, index, split="test"):
    """Equal-weighted universe, rebalanced daily: the average stock, a fair benchmark for stock picking."""
    sub = df[df.split == split]
    r = sub.pivot(index="Date", columns="Ticker", values="Close").pct_change().mean(axis=1).fillna(0)
    return (1 + r).cumprod().reindex(index).ffill()


def compare(curves):
    """Metrics table for {name: equity Series}."""
    return pd.DataFrame({name: metrics(c) for name, c in curves.items()}).T


def latest_trades(df, proba, k=5, threshold=0.0):
    """Latest picks: top-k by probability on the last date with complete data.

    Investor flows are published after the close, so a run during trading hours has today's prices but
    no flows yet: that partial day is skipped.
    """
    last = df[df.Date == df.loc[df.foreign_net_ratio_1d.notna(), "Date"].max()]
    return last[last[proba] >= threshold].nlargest(k, proba)[["Date", "Ticker", "Close", proba]]
