"""End-to-end workflow: data -> features -> models -> simulation -> latest trades.

    uv run python pipeline.py --source download   # incremental update from Naver/Yahoo/FRED
    uv run python pipeline.py --source file       # processed dataset from Google Drive, no downloads
    uv run python pipeline.py --train             # refit models (add --tune to rerun the grid search)
"""
import argparse
import json
import os
import warnings

import gdown
import pandas as pd
import requests

import data
import features
import model
import simulate
from config import DATASET_DRIVE_ID, MODELS, PARAMS, PROCESSED, STRATEGY

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


def load_dataset(source):
    if source == "download":
        return features.build(data.update_all())
    path = PROCESSED / "dataset.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=DATASET_DRIVE_ID, output=str(path))
    return features.load()


def score(df, train=False, tune=False):
    """Tunes if asked (or no saved parameters), refits if asked (or no saved models), otherwise only predicts."""
    if tune or not PARAMS.exists():
        return model.fit_predict(df)
    if train or not any(MODELS.glob("*.joblib")):
        return model.fit_predict(df, best={k: (v,) for k, v in json.loads(PARAMS.read_text()).items()})
    return model.predict(df)


def notify(text):
    """Sends a Telegram message when TELEGRAM_TOKEN and TELEGRAM_CHAT_ID are set."""
    token, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if token and chat:
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage", data={"chat_id": chat, "text": text}, timeout=30)


def run(source="file", train=False, tune=False):
    df = score(load_dataset(source), train, tune)
    rules, auc, base = model.evaluate(df)
    print(f"Test AUC:\n{auc.round(4)}\nBase rate {base:.3f}\n")

    equity, trades = simulate.exact(df, **STRATEGY)
    curves = ({"strategy": equity / equity.iloc[0]} | simulate.benchmark(data.market_cached(), equity.index)
              | {"equal_weight": simulate.equal_weight(df, equity.index)})
    print(simulate.compare(curves).round(3), "\n")

    picks = simulate.latest_trades(df, STRATEGY["proba"], STRATEGY["k"], STRATEGY.get("threshold", 0))
    as_of = picks.Date.max()
    picks = picks.merge(data.universe()[["ticker", "name"]], left_on="Ticker", right_on="ticker").drop(columns="ticker")
    picks.to_csv(PROCESSED / "latest_trades.csv", index=False)
    message = f"Top picks for the next {features.HORIZON} trading days (as of {as_of:%Y-%m-%d}):\n" + picks.to_string(index=False)
    print(message)
    notify(message)
    return df, equity, trades


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["file", "download"], default="file")
    p.add_argument("--train", action="store_true", help="refit models with the saved best parameters")
    p.add_argument("--tune", action="store_true", help="rerun the grid search, then refit")
    run(**vars(p.parse_args()))
