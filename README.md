# KOSPI stock picker with Korean investor flows

Course project for the [DataTalksClub Stock Markets Analytics Zoomcamp](https://github.com/DataTalksClub/stock-markets-analytics-zoomcamp) (2026).

## Problem

Korea's stock market is driven to an unusual degree by foreign investors: they own about a third of KOSPI, and their daily net buying is published per stock. This project asks whether a model that combines price action with **who is buying** (foreign, institutional or retail investors) can pick KOSPI stocks that beat the market over the next month (20 trading days).

The end product is a daily job that, after the Seoul close, downloads the latest data, scores the 300 largest KOSPI stocks, and outputs the top 10 to buy with 1/20 of the portfolio, sized by probability, and hold for 20 trading days with a 25% stop-loss. It is backtested against the KODEX 200 ETF, the investable KOSPI 200 with dividends.

What's new compared with the course setup: a different market (Korea, ±30% daily price limits, a sell-side transaction tax), a different data provider (Naver Finance investor flows), a target relative to the market (beat KOSPI) instead of absolute growth, and stocks ranked against each other every day.

## Data sources

| Source | What | How |
|---|---|---|
| Naver Finance mobile API (new) | KOSPI market-cap ranking (universe); daily foreign / institutional / retail net buying and foreign ownership per stock, 2005 onwards | JSON endpoints in [`data.py`](data.py), 60 days per request, paged backwards |
| Yahoo Finance (lecture) | Adjusted daily OHLCV for each stock (`.KS`); KOSPI, KOSDAQ, S&P 500, SOX, VIX, USD/KRW, US 10Y, oil, gold, Nikkei, Shanghai; KODEX 200 ETF benchmark | `yfinance` |
| FRED (lecture) | Fed funds, US 2Y/10Y; Korean 10Y and 3M rates | CSV endpoint |

Universe: the 300 largest KOSPI common stocks by market cap (ETFs and preferred shares excluded; 8 REITs and infrastructure funds listed as stocks are included), 2006 to today: **~1.2M stock-days**. The universe is today's list, so the backtest has survivorship bias: stocks that were delisted or shrank out of the top 300 are missing. This flatters absolute returns, but it affects the benchmark comparison less because every strategy draws from the same pool.

Raw data is cached in `data/raw` (not in git) and updated incrementally: each run fetches only the days after the last cached date.

The processed dataset (256 MB parquet, all features and targets) is on [Google Drive](https://drive.google.com/file/d/1eykwie4kLS_5wQpzrY_eIhOitIhsWfyE/view?usp=sharing). The `file` regime downloads it automatically.

## Features

One table, keyed by `Ticker` × `Date` ([`features.py`](features.py)). Feature sets:

- **TO_PREDICT**: `is_outperform_20d_future` (target: beats KOSPI over 20 trading days), `is_positive_growth_20d_future`, `growth_future_20d`, `excess_growth_future_20d`
- **NUMERICAL**: 114 columns in the groups below
- **CATEGORICAL → DUMMIES**: calendar and binned features (~95 dummy columns)

| Group | Features | Description |
|---|---|---|
| Growth | `growth_{1,3,5,10,20,60,120,252}d` | Close / close n trading days ago |
| Trend | `sma{10,20,50,200}_rel`, `growing_moving_average` | Price relative to moving averages; SMA10 > SMA20 flag |
| Oscillators | `rsi`, `stoch_k`, `stoch_d`, `willr`, `cci`, `mfi`, `bb_pctb` | Overbought / oversold measures, 14- or 20-day windows |
| MACD | `macd`, `macdsignal`, `macdhist` | 12/26/9 EMA MACD, scaled by price |
| Volatility | `volatility`, `volatility_ratio`, `natr`, `high_minus_low_relative` | 30-day annualised vol, 10d/60d vol ratio, normalised ATR, daily range |
| Volume | `ln_volume`, `volume_ratio_20d`, `obv_change_20d` | Log volume, volume vs its 20-day average, 20-day OBV change |
| 52-week range | `dist_52w_high`, `dist_52w_low` | Close relative to the 52-week high / low |
| Price limit | `limit_move` | Daily move beyond ±29% (KRX limit is ±30%) |
| **Investor flows (new)** | `{foreign,institution,retail}_net_ratio_{1,5,20,60}d` | Net shares bought by each investor type over n days ÷ total volume (split-invariant) |
| | `foreign_hold`, `foreign_hold_change_{5,20,60}d` | Foreign ownership % and its change |
| | `foreign_buy_streak` | Consecutive days of foreign net buying (+) or selling (−) |
| | `smart_money_buy` | Foreigners and institutions both net buyers today |
| Market | `growth_{kospi,kosdaq,snp500,sox,vix,usdkrw,us10y,oil,gold,nikkei,shanghai}_{1,5,20,60}d`, `vix`, `us10y` | Market moves. Series that close after Seoul (US, China, FX) are lagged one day |
| Market regime | `kospi_above_sma200`, `kospi_volatility_20d` | KOSPI trend and volatility |
| Macro | `dgs10`, `dgs2`, `fedfunds`, `kr_10y`, `kr_3m`, `us_curve`, `kr_curve`, `kr_us_spread` | Rates, yield curves, Korea–US spread. Monthly series lagged by publication delay |
| Cross-sectional ranks | `rank_{growth_5d,growth_20d,growth_60d,foreign_net_ratio_20d,institution_net_ratio_20d,volatility,volume_ratio_20d}` | Percentile rank among all stocks that day |
| Binned (dummies) | `rsi_bin`, `vol_regime`, `foreign_flow_bin`, `pos_52w`, `kospi_regime` | RSI zones, market-volatility regime, foreign-flow quintile, position in 52-week range, bull/bear |
| Calendar (dummies) | `Month`, `Weekday`, `month_wom` | Month, weekday, month × week of month |

Temporal split: train 2006–2018, validation 2019–2021, test 2022 onwards.

## Modeling

[`model.py`](model.py): decision tree and random forest (lecture), logistic regression and XGBoost (new), plus `ens`, the average of the four models' probabilities. Hyperparameters are tuned by grid search on validation AUC ([`tuning_log.csv`](tuning_log.csv), best values in [`best_params.json`](best_params.json)). The tuned models are then refit on train+validation.

Decision rules on the probabilities: `pred_<model>_55` / `_60` (probability ≥ 0.55 / 0.60) and `pred_<model>_top5` / `_top10` (the 5 or 10 highest probabilities each day).

| Test 2022–2026 | AUC | Best rule precision (base rate 46%) |
|---|---|---|
| Decision tree | 0.508 | |
| Random forest | 0.510 | `rf_60`: 63% |
| Logistic regression | 0.508 | `lr_60`: 61% |
| XGBoost | 0.498 | `xgb_60`: 56% |
| Ensemble | 0.507 | `ens_60`: 65% |

## Trading simulation

[`simulate.py`](simulate.py), test period 2022-01 to 2026-12, round-trip cost 0.3% (commission + 0.20% securities transaction tax + slippage):

- **Vector simulations** for every rule: `sim1` trades all signals; `sim2` trades only when KOSPI is above its 200-day average.
- **Exact simulation** with reinvestment: KRW 100M in 20 overlapping sleeves. Each day one sleeve buys the top-k picks and holds them 20 days. Options: a probability threshold, probability-weighted sizing, a stop-loss on the daily low, and a regime filter.

| Strategy | CAGR | Sharpe | Max drawdown |
|---|---|---|---|
| **Ensemble top 10, probability-weighted, 25% stop-loss (best)** | **18.0%** | **0.82** | −35% |
| Ensemble top 10, equal weight, no stop | 18.2% | 0.79 | −38% |
| Random forest ≥ 0.6, top 10 (low risk) | 10.7% | 0.73 | **−16%** |
| KODEX 200 ETF (benchmark, with dividends) | 17.3% | 0.65 | −50% |
| Equal-weighted universe | 15.0% | 0.75 | −30% |
| KOSPI index | 11.6% | 0.52 | −49% |

The best strategy also has a better worst 1-year return than the ETF (−17% vs −19%) and a median rolling 1-year return of 29% vs 13%. The stop level was chosen by comparing variants on the test period, which slightly flatters it. The plain top 10 involves no such choice and also beats the benchmark. Other variants tested: a 15–30% stop-loss, a KOSPI regime filter (missed the 2025–26 rally) and probability thresholds.

Results vary by a few tenths of a point between platforms (e.g. 17.7% CAGR when trained in Docker on Linux): multithreaded tree training isn't bit-identical across operating systems, and benchmark figures move as fresh market data is downloaded.

The notebook has the full comparison, equity curves, rolling returns, and a breakdown of precision by year, month, volatility regime, company size and ticker.

## Findings and difficulties

- **Predicting direction failed.** Whether a stock rises over the next 5 days mostly depends on the market's direction, and stock-level features can't predict that (validation AUC ~0.50). Predicting *outperformance* worked (AUC 0.53–0.54 on validation).
- **Costs decide the horizon.** On a 5-day horizon the picks did beat the average stock (+0.1–0.2% a week), but turning the portfolio over weekly costs ~15% a year. On a 20-day horizon the edge survives costs.
- **The signal is low volatility plus short-term reversal.** Calm stocks that lagged last month tend to outperform next month. Retail net buying predicts outperformance in every period. Foreign net buying was a contrarian signal before 2019 and has disappeared since.
- **The strategy depends on the market regime.** Picks worked in 2022–2024 (59–61% precision in 2022 and 2024) and failed in 2025 (39%), when a narrow rally in high-volatility semiconductor and defense stocks led the market.
- **The worst picks were a manipulation case.** The 10 worst predictions are Samchully during the April 2023 SG Securities CFD collapse. Stocks manipulated upward slowly look calm and steady, which is exactly what the model favours.
- **AUC hides where the edge is.** Test AUC is ~0.51, but the most confident predictions reach 61–65% precision. A strategy only buys the top of the ranking, so that's what matters.
- **Data access.** KRX's data portal now requires a login, which breaks `pykrx` beyond basic OHLCV. Investor flows and the universe therefore come from Naver's mobile JSON API.
- **Biases.** The universe is today's top 300, so the backtest has survivorship bias (see above). The models are trained once (2006–2021), not retrained walk-forward, and with no gap between splits: the labels of the last 20 training days look into the first days of the next split. Entries are at the signal day's close (achievable in the KRX closing auction).

## How to run

Setup ([uv](https://docs.astral.sh/uv/)). On macOS, XGBoost also needs `brew install libomp`.

```bash
git clone https://github.com/salexyun/kospi-stock-picker.git && cd kospi-stock-picker
uv sync              # creates .venv with all dependencies; `uv run` uses it without activating
```

```bash
uv run python pipeline.py --source file      # regime 1: processed dataset from Google Drive, no data download or transforms
uv run python pipeline.py --source download  # regime 2: incremental download + rebuild features
uv run python pipeline.py --train            # refit models with best_params.json (--tune reruns the grid search)
```

The first run in a fresh clone trains the models from `best_params.json` (~5 minutes); later runs only predict. Each run prints test metrics, the strategy vs benchmarks, and the latest picks (also saved to `data/processed/latest_trades.csv`). Set `TELEGRAM_TOKEN` and `TELEGRAM_CHAT_ID` to have the picks sent to Telegram.

[`project.ipynb`](project.ipynb) runs the same workflow step by step, with EDA and analysis.

Daily cron job, after Naver publishes the day's flows (Seoul time):

```cron
0 18 * * 1-5 cd /path/to/repo && uv run python pipeline.py --source download >> data/cron.log 2>&1
```

Docker:

```bash
docker build -t kospi-picker .
docker run --rm kospi-picker                       # file regime
docker run --rm kospi-picker --source download
```

| File | Step |
|---|---|
| [`config.py`](config.py) | Universe size, dates, horizon, costs, chosen strategy |
| [`data.py`](data.py) | Download and incremental caching |
| [`features.py`](features.py) | Combined dataset, features, targets, split |
| [`model.py`](model.py) | Tuning, training, prediction, decision rules |
| [`simulate.py`](simulate.py) | Vector and exact simulations, metrics, benchmarks |
| [`pipeline.py`](pipeline.py) | End-to-end command-line workflow, Telegram notifications |
