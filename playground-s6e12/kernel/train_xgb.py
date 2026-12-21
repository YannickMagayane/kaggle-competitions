"""XGBoost sur GPU, validation croisée à cinq plis (mêmes plis que src/cv.py)."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SEED = 42
data = next(p for p in Path("/kaggle/input").rglob("train.csv") if "s6e12" in str(p)).parent
train, test = pd.read_csv(data / "train.csv"), pd.read_csv(data / "test.csv")
y = (train.pop("attrition") == "Yes").astype("int8")
ids = test["id"]
X, T = train.drop(columns="id"), test.drop(columns="id")
for col in X.columns:
    if pd.api.types.is_numeric_dtype(X[col]) and X[col].dtype != bool:
        X[col], T[col] = X[col].astype("float32"), T[col].astype("float32")
    else:
        a, b = X[col].astype(str), T[col].astype(str)
        cats = sorted(set(a) | set(b))
        X[col], T[col] = pd.Categorical(a, categories=cats), pd.Categorical(b, categories=cats)

CONFIGS = {
    "xgb_d3": dict(max_depth=3, learning_rate=0.05, colsample_bytree=0.4, min_child_weight=50, reg_lambda=10),
    "xgb_d5": dict(max_depth=5, learning_rate=0.03, colsample_bytree=0.3, min_child_weight=100, reg_lambda=20),
}
splits = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
print("XGBoost", xgb.__version__, flush=True)
for name, params in CONFIGS.items():
    oof, pt = np.zeros(len(y)), np.zeros(len(T))
    for f, (tr, va) in enumerate(splits):
        start = time.time()
        model = xgb.XGBClassifier(
            n_estimators=8000, subsample=0.8, tree_method="hist", device="cuda", enable_categorical=True,
            eval_metric="auc", early_stopping_rounds=150, random_state=SEED, **params)
        model.fit(X.iloc[tr], y.iloc[tr], eval_set=[(X.iloc[va], y.iloc[va])], verbose=False)
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
        pt += model.predict_proba(T)[:, 1] / 5
        print(f"{name} pli {f} | AUC {roc_auc_score(y.iloc[va], oof[va]):.5f} | arbres {model.best_iteration} | {time.time() - start:.0f} s", flush=True)
    print(f"{name} AUC hors pli {roc_auc_score(y, oof):.5f}", flush=True)
    np.savez_compressed(f"{name}.npz", oof=oof.astype("float32"), pt=pt.astype("float32"), ids=ids)
print("TERMINE", flush=True)
