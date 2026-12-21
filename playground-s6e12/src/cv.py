"""Validation croisée à cinq plis. Usage : cv.py {lgbm|logit} PLI [PLI ...]

Enregistre pour chaque pli les prédictions de validation et de test dans out/.
"""
import sys
import time

import lightgbm as lgb
import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from common import ROOT, SEED, load

name, folds = sys.argv[1], [int(f) for f in sys.argv[2:]]
X, y, T, _ = load()
num = list(X.select_dtypes("number").columns)
cat = [c for c in X.columns if c not in num]
splits = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))


def fit_lgbm(Xa, ya, Xv, yv):
    model = lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.12, num_leaves=12, min_child_samples=200, max_bin=127,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.4, reg_lambda=10,
        n_jobs=6, random_state=SEED, verbose=-1,
    )
    model.fit(Xa, ya, eval_X=Xv, eval_y=yv, eval_metric="auc",
              callbacks=[lgb.early_stopping(50, verbose=False)])
    return model, model.best_iteration_


def fit_logit(Xa, ya, Xv, yv):
    prep = make_column_transformer(
        (SplineTransformer(n_knots=5, degree=3, knots="uniform", sparse_output=True), num),
        (OneHotEncoder(handle_unknown="ignore"), cat),
    )
    model = make_pipeline(prep, LogisticRegression(C=1.0, max_iter=300))
    model.fit(Xa, ya)
    return model, int(model[-1].n_iter_[0])


for f in folds:
    start = time.time()
    tr, va = splits[f]
    model, info = {"lgbm": fit_lgbm, "logit": fit_logit}[name](X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va])
    pv = model.predict_proba(X.iloc[va])[:, 1]
    np.savez(ROOT / f"out/{name}_{f}.npz", va=va, pv=pv, pt=model.predict_proba(T)[:, 1])
    print(f"{name} pli {f} | AUC {roc_auc_score(y.iloc[va], pv):.5f} | itérations {info} | {time.time() - start:.0f} s", flush=True)
