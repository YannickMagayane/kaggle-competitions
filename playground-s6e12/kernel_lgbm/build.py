"""Builds the LightGBM notebook published on Kaggle."""
import json
from pathlib import Path

MD, CODE = "markdown", "code"
cells = [
    (MD, """# Playground S6E12: Employee Attrition with LightGBM

| Measure | AUC |
|---|---|
| 5-fold cross-validation (out of fold) | **0.83582** |
| Kaggle public score | **0.83723** |

**Method:** LightGBM on the 27 original features, native categories, average of 5 models.

**Tried without gain (fold 0, baseline 0.83595):** ratios and a prediction from the original dataset (0.83532), target encoding of values and pairs (0.83476), logistic regression with splines (0.83226).

**Next step:** [From LightGBM to a Clean Stack](https://www.kaggle.com/code/yannickmagayane/s6e12-from-lightgbm-to-a-clean-stack). Code: [GitHub](https://github.com/YannickMagayane/kaggle-competitions)."""),
    (CODE, """import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SEED = 42
data = next(p for p in Path("/kaggle/input").rglob("train.csv") if "s6e12" in str(p)).parent
train = pd.read_csv(data / "train.csv")
test = pd.read_csv(data / "test.csv")
y = (train.pop("attrition") == "Yes").astype("int8")
ids = test["id"]
X, T = train.drop(columns="id"), test.drop(columns="id")
print("LightGBM", lgb.__version__, "| train", X.shape, "| test", T.shape, "| attrition rate", round(y.mean(), 4))"""),
    (MD, "## Preparation\n\nNumbers as `float32`, text as categories shared by train and test."),
    (CODE, """for col in X.columns:
    if pd.api.types.is_numeric_dtype(X[col]) and X[col].dtype != bool:
        X[col], T[col] = X[col].astype("float32"), T[col].astype("float32")
    else:
        a, b = X[col].astype(str), T[col].astype(str)
        cats = sorted(set(a) | set(b))
        X[col], T[col] = pd.Categorical(a, categories=cats), pd.Categorical(b, categories=cats)"""),
    (MD, "## Training\n\nFive stratified folds, with early stopping on the validation AUC."),
    (CODE, """oof, pt = np.zeros(len(y)), np.zeros(len(T))
gain = np.zeros(X.shape[1])
for f, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y)):
    start = time.time()
    model = lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.12, num_leaves=12, min_child_samples=200, max_bin=127,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.4, reg_lambda=10, random_state=SEED, verbose=-1)
    model.fit(X.iloc[tr], y.iloc[tr], eval_set=[(X.iloc[va], y.iloc[va])], eval_metric="auc",
              callbacks=[lgb.early_stopping(50, verbose=False)])
    oof[va] = model.predict_proba(X.iloc[va])[:, 1]
    pt += model.predict_proba(T)[:, 1] / 5
    gain += model.booster_.feature_importance("gain") / 5
    print(f"fold {f} | AUC {roc_auc_score(y.iloc[va], oof[va]):.5f} | trees {model.best_iteration_} | {time.time() - start:.0f} s")
print(f"out-of-fold AUC: {roc_auc_score(y, oof):.5f}")"""),
    (MD, "## Most useful features\n\nShare of the total gain for each feature."),
    (CODE, "(pd.Series(gain, X.columns) / gain.sum()).sort_values(ascending=False).head(12).round(3)"),
    (MD, "## Submission file"),
    (CODE, """sub = pd.DataFrame({"id": ids, "attrition": pt})
assert sub["attrition"].between(0, 1).all() and sub["id"].is_unique
sub.to_csv("submission.csv", index=False)
sub.head()"""),
]
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
      "cells": [{"id": f"c{i}", "cell_type": k, "metadata": {}, "source": s.splitlines(keepends=True),
                 **({"outputs": [], "execution_count": None} if k == CODE else {})} for i, (k, s) in enumerate(cells)]}
for k, s in cells:
    if k == CODE:
        compile(s, "cell", "exec")
Path(__file__).with_name("lgbm.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
