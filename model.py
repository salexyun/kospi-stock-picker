"""Modeling step: tune on validation, refit on train+validation, score every row.

Models: DecisionTree and RandomForest (lecture), LogisticRegression and XGBoost (new).
Each model adds a probability column `proba_<name>`; decision rules on top of the
probabilities turn them into `pred_*` signals (thresholds and top-k per day).
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import MODELS, PARAMS, TUNING_LOG
from features import EXCESS, TARGET, feature_sets

GRIDS = {
    "dt": (lambda **p: DecisionTreeClassifier(random_state=42, min_samples_leaf=200, **p),
           [{"max_depth": d} for d in (4, 7, 10, 13)]),
    "rf": (lambda **p: RandomForestClassifier(n_estimators=100, max_features="sqrt", min_samples_leaf=100, n_jobs=-1, random_state=42, **p),
           [{"max_depth": d} for d in (8, 12, 16)]),
    "lr": (lambda **p: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, **p)),
           [{"C": c} for c in (0.01, 0.1, 1.0)]),
    "xgb": (lambda **p: XGBClassifier(n_estimators=300, subsample=0.8, colsample_bytree=0.5, tree_method="hist",
                                      n_jobs=-1, random_state=42, eval_metric="auc", **p),
            [{"max_depth": d, "learning_rate": lr} for d in (4, 6) for lr in (0.03, 0.1)]),
}
THRESHOLDS = (0.55, 0.6)
TOP_K = (5, 10)


def design_matrix(df):
    numerical, dummies = feature_sets(df)
    X = pd.concat([df[numerical].astype("float32"), dummies], axis=1)
    return X.replace([np.inf, -np.inf], np.nan).fillna(0)


def tune(X, y, split, sample=300_000):
    """Grid search on a train subsample, scored by validation AUC. Returns {model: (best_params, auc)} and the full log."""
    train = np.flatnonzero(split == "train")
    train = np.random.default_rng(42).choice(train, min(sample, len(train)), replace=False)
    valid = split == "validation"
    log, best = [], {}
    for name, (make, grid) in GRIDS.items():
        for params in grid:
            m = make(**params).fit(X.iloc[train], y.iloc[train])
            auc = roc_auc_score(y[valid], m.predict_proba(X[valid])[:, 1])
            log.append({"model": name, **params, "val_auc": auc})
            print(f"  {name} {params} val AUC={auc:.4f}", flush=True)
            if auc > best.get(name, ({}, 0))[1]:
                best[name] = (params, auc)
    return best, pd.DataFrame(log)


def fit_predict(df, best=None):
    """Adds proba_* and pred_* columns. With best=None, tunes first; saves models and params to data/models."""
    X, y, split = design_matrix(df), df[TARGET], df.split.to_numpy()
    if best is None:
        best, log = tune(X, y, split)
        MODELS.mkdir(parents=True, exist_ok=True)
        log.to_csv(TUNING_LOG, index=False)
        PARAMS.write_text(json.dumps({k: v[0] for k, v in best.items()}, indent=2))
    fit_rows = np.isin(split, ["train", "validation"]) & df[EXCESS].notna().to_numpy()
    MODELS.mkdir(parents=True, exist_ok=True)
    for name, (params, *_) in best.items():
        model = GRIDS[name][0](**params).fit(X[fit_rows], y[fit_rows])
        joblib.dump((model, X.columns.tolist()), MODELS / f"{name}.joblib")
        df[f"proba_{name}"] = model.predict_proba(X)[:, 1]
    add_rules(df)
    return df


def predict(df):
    """Scores rows with saved models (no training)."""
    X = design_matrix(df)
    for path in sorted(MODELS.glob("*.joblib")):
        model, columns = joblib.load(path)
        df[f"proba_{path.stem}"] = model.predict_proba(X.reindex(columns=columns, fill_value=0))[:, 1]
    add_rules(df)
    return df


def add_rules(df):
    """Decision rules: probability thresholds, and top-k highest probabilities per day.

    Also adds proba_ens: the average of the models' probabilities.
    """
    models = [c for c in df.columns if c.startswith("proba_") and c != "proba_ens"]
    df["proba_ens"] = df[models].mean(axis=1)
    for p in [*models, "proba_ens"]:
        name = p.removeprefix("proba_")
        for t in THRESHOLDS:
            df[f"pred_{name}_{round(t * 100)}"] = (df[p] >= t).astype(int)
        rank = df.groupby("Date")[p].rank(ascending=False, method="first")
        for k in TOP_K:
            df[f"pred_{name}_top{k}"] = (rank <= k).astype(int)
    return df


def evaluate(df, split="test"):
    """AUC per model, and precision / number of signals per decision rule."""
    sub = df[(df.split == split) & df[EXCESS].notna()]
    rows = [{"rule": p, "signals": int(sub[p].sum()), "signals_per_day": sub.groupby("Date")[p].sum().mean(),
             "precision": precision_score(sub[TARGET], sub[p], zero_division=0)}
            for p in [c for c in df.columns if c.startswith("pred_")]]
    aucs = {p.removeprefix("proba_"): roc_auc_score(sub[TARGET], sub[p]) for p in df.columns if p.startswith("proba_")}
    return pd.DataFrame(rows).set_index("rule"), pd.Series(aucs, name=f"{split}_auc"), sub[TARGET].mean()
