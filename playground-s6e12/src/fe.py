"""LightGBM avec variables ajoutées. Usage : fe.py {orig|te|all} PLI [PLI ...]"""
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import ROOT, SEED, load
from features import add_original, add_ratios, target_encode

variant, folds = sys.argv[1], [int(f) for f in sys.argv[2:]]
X, y, T, _ = load()
y = y.to_numpy()
splits = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
full = pd.concat([X, T], ignore_index=True)
n = len(X)
base = add_ratios(add_original(full)) if variant in ("orig", "all") else full
for f in folds:
    start = time.time()
    tr, va = splits[f]
    data = base if variant == "orig" else pd.concat([base, target_encode(full, tr, y[tr])], axis=1)
    model = lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.12, num_leaves=12, min_child_samples=200, max_bin=127,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.4, reg_lambda=10, n_jobs=6, random_state=SEED, verbose=-1)
    model.fit(data.iloc[tr], y[tr], eval_X=data.iloc[va], eval_y=y[va], eval_metric="auc",
              callbacks=[lgb.early_stopping(50, verbose=False)])
    pv = model.predict_proba(data.iloc[va])[:, 1]
    np.savez(ROOT / f"out/fe_{variant}_{f}.npz", va=va, pv=pv, pt=model.predict_proba(data.iloc[n:])[:, 1])
    print(f"{variant} pli {f} | AUC {roc_auc_score(y[va], pv):.5f} | arbres {model.best_iteration_} | {time.time() - start:.0f} s", flush=True)
    top = sorted(zip(model.booster_.feature_importance("gain"), data.columns), reverse=True)[:8]
    print("  top :", ", ".join(c for _, c in top), flush=True)
