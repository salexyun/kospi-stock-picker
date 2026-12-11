"""Project-wide settings: universe, dates, paths, horizon and costs."""
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data"
RAW, PROCESSED, MODELS = DATA / "raw", DATA / "processed", DATA / "models"
PARAMS = ROOT / "best_params.json"  # tuned hyperparameters (committed; models themselves are not)
TUNING_LOG = ROOT / "tuning_log.csv"  # every grid-search result (committed)

START = "2006-01-01"   # Naver investor-flow history starts in late 2005
N_TICKERS = 300        # top KOSPI common stocks by current market cap
HORIZON = 20           # trading days ahead (about one month)
FEE = 0.003            # round trip: ~0.015% x2 broker + 0.20% sell-side securities tax + slippage

# Google Drive file id of the published dataset (regime "file"); set after uploading data/processed/dataset.parquet
DATASET_DRIVE_ID = "1eykwie4kLS_5wQpzrY_eIhOitIhsWfyE"

# Best strategy from the backtests (see README): passed to simulate.exact
# top 10 by ensemble probability, sized by probability, 25% stop-loss on the daily low
STRATEGY = {"proba": "proba_ens", "k": 10, "weight_by_proba": True, "stop_loss": 0.25}
