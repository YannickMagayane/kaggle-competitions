"""Builds the public walkthrough notebook. Stacking functions are taken from kernel_stack_clean/stack_clean.py."""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCORES = json.loads((HERE / "scores.json").read_text())
stack_src = (HERE.parent / "kernel_stack_clean" / "stack_clean.py").read_text()
functions = stack_src[stack_src.index("def sigmoid"):stack_src.index("start = time.time()")].strip()
excluded = re.search(r"^EXCLUDED = .*$", stack_src, re.M).group(0)

cells = []


def md(text):
    cells.append(("markdown", text.strip()))


def code(text):
    cells.append(("code", text.strip()))


md(f"""
# S6E12: From a Single LightGBM to a Clean Stack

**Goal:** predict the probability that an employee leaves (`attrition`), scored with ROC AUC.

| Step | Cross-validation AUC | Public score |
|---|---|---|
| 1. LightGBM on the raw features | 0.83582 | 0.83723 |
| 2. Blend of four of my models | 0.83636 | 0.83762 |
| 3. Stack of 393 public models | 0.83789 (likely optimistic) | 0.83873 |
| **4. Clean stack of 354 public models (this notebook)** | **{SCORES['cv']}** | **{SCORES['lb']}** |

**What you will find here**

1. A look at the data
2. A simple LightGBM baseline, trained live
3. My other models, and the ideas that did not help
4. Why a stack's validation score can be too good, and how I cleaned mine
5. The stack itself, trained live, and the submission

**Whose work is this?** The baseline, my own models and the stacking code are mine. The 354 stacked models were trained by other Kaggle participants. They are credited in section 6. Please upvote their work.

Code and experiments: [github.com/YannickMagayane/kaggle-competitions](https://github.com/YannickMagayane/kaggle-competitions)
""")
code("""
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

INPUT = Path("/kaggle/input")
SEED = 42
comp = next(INPUT.rglob("sample_submission.csv")).parent
bank = next(INPUT.rglob("members.csv")).parent

train = pd.read_csv(comp / "train.csv")
test = pd.read_csv(comp / "test.csv")
y = (train["attrition"] == "Yes").to_numpy().astype("float32")
ids = test["id"]
features = [c for c in train.columns if c not in ("id", "attrition")]
print(f"train {len(train):,} rows | test {len(test):,} rows | {len(features)} features")
print(f"missing values: {int(train.isna().sum().sum())} | attrition rate: {y.mean():.2%}")
""")
md("""
## 1. The data

The rows are synthetic and were generated from a 5,000-row HR dataset. Nothing is missing, and about 18% of employees leave.

How well does each numeric feature rank employees **on its own**? An AUC of 0.5 means no signal. Values below 0.5 mean that a higher value goes with staying, so the table shows the distance from 0.5.
""")
code("""
numeric = [c for c in features if pd.api.types.is_numeric_dtype(train[c]) and train[c].dtype != bool]
solo = pd.Series({c: roc_auc_score(y, train[c]) for c in numeric})
table = pd.DataFrame({"auc": solo, "strength": (solo - 0.5).abs(), "goes with": np.where(solo > 0.5, "leaving", "staying")})
table.sort_values("strength", ascending=False).head(10).round(3)
""")
md("""
Low engagement, high burnout and weak manager support carry most of the signal. Work arrangement matters too: on-site employees leave about twice as often as remote ones.
""")
code("""
pd.Series(y).groupby(train["work_mode"]).agg(attrition_rate="mean", employees="size").sort_values("attrition_rate", ascending=False).round(3)
""")
md("""
### Data quality, and a drift alarm that was false

I scanned both files with [iragi](https://pypi.org/project/iragi/) 0.6.4, a data quality package that I wrote. This notebook runs without internet access, so I ran the scan on my computer:

| | Train | Test |
|---|---|---|
| Quality score | 95.4 / 100 | 95.5 / 100 |
| Missing values | 0 | 0 |
| Duplicate rows | 0 | 0 |

The scan also listed 17 drifted columns. That alarm was false: this version compares the *number* of outliers in each file, and train has 2.3 times more rows than test. The cell below checks the numeric columns with a Kolmogorov-Smirnov test, which does not depend on the row counts in that way.
""")
code("""
from scipy.stats import ks_2samp

frames = [pd.read_csv(comp / f"{name}.csv") for name in ("train", "test")]
numeric = frames[1].drop(columns="id").select_dtypes("number").columns
drift = pd.DataFrame([(c, *ks_2samp(frames[0][c], frames[1][c])) for c in numeric], columns=["column", "KS", "p_value"])
print("largest KS:", round(drift["KS"].max(), 4), "| smallest p-value:", round(drift["p_value"].min(), 3))
drift.sort_values("KS", ascending=False).head()
""")
md("""
## 2. Baseline: LightGBM

Small trees (12 leaves) work best here because the signal is close to additive. Categories are passed natively. Five stratified folds with seed 42 are used for every model in this notebook, so all scores are comparable.
""")
code("""
X, T = train[features].copy(), test[features].copy()
for c in features:
    if c in numeric:
        X[c], T[c] = X[c].astype("float32"), T[c].astype("float32")
    else:
        a, b = X[c].astype(str), T[c].astype(str)
        levels = sorted(set(a) | set(b))
        X[c], T[c] = pd.Categorical(a, categories=levels), pd.Categorical(b, categories=levels)

lgbm_oof = np.zeros(len(y))
for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y)):
    start = time.time()
    model = lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.12, num_leaves=12, min_child_samples=200, max_bin=127, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.4, reg_lambda=10, random_state=SEED, verbose=-1)
    model.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])], eval_metric="auc",
              callbacks=[lgb.early_stopping(50, verbose=False)])
    lgbm_oof[va] = model.predict_proba(X.iloc[va])[:, 1]
    print(f"fold {fold} | AUC {roc_auc_score(y[va], lgbm_oof[va]):.5f} | {model.best_iteration_} trees | {time.time() - start:.0f} s")
print(f"out-of-fold AUC: {roc_auc_score(y, lgbm_oof):.5f}")
""")
md("""
## 3. My other models, and what did not help

These were trained in separate runs. The code for the first five is in the GitHub repository.

| Model | 5-fold AUC |
|---|---|
| XGBoost, depth 5 (GPU) | 0.83629 |
| XGBoost, depth 3 (GPU) | 0.83619 |
| CatBoost (GPU) | 0.83597 |
| LightGBM | 0.83582 |
| Neural network with binned inputs (GPU) | 0.83516 |
| LightGBM with target encoding | 0.83487 |
| **Logistic stack of these six** | **0.83645** |

Early stopping uses the validation fold, so these scores may be slightly optimistic.

**Ideas that did not help on their own** (first fold only, LightGBM baseline 0.83595):

| Idea | AUC |
|---|---|
| Ratios, plus a prediction from a model trained on the original dataset | 0.83532 |
| Target encoding of values and pairs | 0.83476 |
| Logistic regression with splines | 0.83226 |

My models agree too much with each other. Going further required more diversity, which is where the public prediction bank comes in.
""")
md("""
## 4. When validation looks too good

A stack learns how to combine out-of-fold (OOF) predictions. This is only fair if no OOF prediction has seen the label of its own row, **and** if all models share the same folds.

My first stack used all 393 models in the bank and scored 0.83789. Then I read [jinusun's notebook](https://www.kaggle.com/code/jinusun/s6e12-generative-tf-oof-stack-lb-0-83880), which tests for this problem carefully and reports two groups that inflate the score:

- **Models trained on 10 folds.** Compared with a five-fold model on the same row, they have seen other rows of the held-out fold, which can reveal label information.
- **One bank whose OOF predictions appear to carry label information.** The evidence is strong but it is not proof, and the cause is unknown.

I removed both groups, 39 models in total. Each fold is also standardized separately, because it comes from a different model.

The validation score of the clean stack is **not directly comparable** with 0.83789: the aim is an honest estimate, not a higher number.

**Correction (December 21).** This version still contains three GIRAFFE models that I should have removed: `giraffe_clean_glm94` and `giraffe_pure_hierglm` were trained on 10 folds, and `giraffe_v4_pure_nested` is a blend that includes 10-fold models. I rebuilt the stack without them, with two newer GIRAFFE models and my own GPU models added. The validation score is the same at five decimals, 0.83776. I keep this notebook unchanged so that it still reproduces the submission in the table above. The corrected code is in the GitHub repository.
""")
code(f"""
{excluded}
members = pd.read_csv(bank / "members.csv")
members = members[(members["group"] == "shared") & members["in_stack"].astype(bool) & members["dup_of"].isna()]
members = members[~members["folds_check"].str.contains("mismatch|10-fold")]
excluded = members["name"].str.contains(EXCLUDED)
print(f"{{len(members)}} candidates, {{int(excluded.sum())}} excluded, {{int((~excluded).sum())}} kept")
members = members[~excluded].reset_index(drop=True)
""")
code("""
folds = [va for _, va in StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)]
Z = np.ones((len(y), len(members) + 1), "float32")    # column 0 is the intercept
Zt = np.ones((len(ids), len(members) + 1), "float32")
for j, name in enumerate(members["name"], 1):
    a = np.load(bank / "oof" / f"{name}.npy", allow_pickle=False)
    b = np.load(bank / "test" / f"{name}.npy", allow_pickle=False)
    assert len(a) == len(y) and len(b) == len(ids) and np.isfinite(a).all() and np.isfinite(b).all(), name
    Zt[:, j] = (b - a.mean(dtype="float64")) / a.std(dtype="float64")
    for va in folds:
        Z[va, j] = (a[va] - a[va].mean(dtype="float64")) / a[va].std(dtype="float64")
print("stack input:", Z.shape, "| best single model:", members["oof_auc"].max())
""")
md("""
## 5. The stack

With hundreds of very similar columns, the safest combiner is a simple one: **logistic regression with an L2 penalty**, solved with Newton's method.

To keep the estimate honest, the penalty is chosen on one split (seed 7), and the final score is measured on another (seed 42). Every row is scored by a stacker that never saw it.
""")
code("CHUNK = 100_000\n\n\n" + functions)
code("""
start = time.time()
choice = {p: roc_auc_score(y, z) for p, z in cross_validate(Z, y, 7, [30, 100, 300]).items()}
best = max(choice, key=choice.get)
print("choosing the penalty (seed 7):", {p: round(float(s), 6) for p, s in choice.items()}, "->", best)

stack_oof = cross_validate(Z, y, 42, [best])[best]
print(f"stack AUC (seed 42): {roc_auc_score(y, stack_oof):.5f} | LightGBM alone: {roc_auc_score(y, lgbm_oof):.5f} | {time.time() - start:.0f} s")
""")
code("""
w = fit(Z, y, np.arange(len(y)), best)
pred = sigmoid((Zt @ w.astype("float32")).astype("float64"))
sub = pd.DataFrame({"id": ids, "attrition": pred})
assert sub["attrition"].between(0, 1).all() and sub["id"].is_unique
sub.to_csv("submission.csv", index=False)
print(f"mean prediction {pred.mean():.4f} | training rate {y.mean():.4f}")
sub.head()
""")
md("""
## 6. Credits

The predictions come from the [S6E12 OOF Super-Bank](https://www.kaggle.com/datasets/dariushafshar/s6e12-oof-super-bank) by **Dariush Afshar** (CC BY 4.0), who collected and checked models from many participants. The table lists every author whose models are used here, with the license of each source.

The checks in section 4 come from **jinusun**.
""")
code("""
credits = members.groupby("original_author").agg(models=("name", "size"), licenses=("licence", lambda s: ", ".join(sorted(set(s)))))
credits.sort_values("models", ascending=False)
""")
md("""
## 7. Takeaways

- A small, well-regularized LightGBM is already a strong baseline on this data.
- Extra features did not beat the raw ones for me. Measuring them on the same folds saved time.
- Stacking many diverse models gave the largest gain.
- A better validation score is not always a better model. Check where every prediction comes from.
- The public score covers only part of the test set, so small differences there are mostly noise.

Questions and corrections are welcome in the comments.
""")

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
      "cells": [{"id": f"c{i}", "cell_type": k, "metadata": {}, "source": s.splitlines(keepends=True),
                 **({"outputs": [], "execution_count": None} if k == "code" else {})} for i, (k, s) in enumerate(cells)]}
for k, s in cells:
    if k == "code":
        compile(s, "cell", "exec")
(HERE / "guide.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print(len(cells), "cells")
