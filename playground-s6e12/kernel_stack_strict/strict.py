"""Strict stack: public five-fold models only, two newer GIRAFFE models and my own six GPU models.

Predictions: "S6E12 OOF Super-Bank" by Dariush Afshar (CC BY 4.0), which collects models from many
Kaggle authors: https://www.kaggle.com/datasets/dariushafshar/s6e12-oof-super-bank
Members that may inflate the cross-validation score are excluded, following the checks published by jinusun:
https://www.kaggle.com/code/jinusun/s6e12-generative-tf-oof-stack-lb-0-83880
- models trained on 10 folds, including three GIRAFFE members that an earlier version missed
  (one is a blend that contains 10-fold models);
- Aman Atar's bank, whose out-of-fold predictions appear to carry label information (strong evidence, not proof).
The penalty is chosen on one split (seed 7) and the score is reported on another (seed 42).
"""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

INPUT = Path(os.environ.get("DATA_ROOT", "/kaggle/input"))
PENALTIES = [300, 1000]
NEW = ["giraffe_hybgen1m_discft_fieldllr", "giraffe_hybgen1m_discft_mean"]  # CC0, by superduperspacezebra
EXCLUDED = r"^amanatar_|_10f|_fo10_|^sametsssx_fieldllr_lr$|hierboost|our10|giraffe_clean_|giraffe_pure_|giraffe_v4_pure"
CHUNK = 100_000


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit(X, y, rows, penalty, w=None, steps=12):
    """Newton's method for L2-penalised logistic regression. Column 0 is the unpenalised intercept."""
    ridge = np.full(X.shape[1], float(penalty))
    ridge[0] = 0
    w = np.zeros(X.shape[1]) if w is None else w.copy()
    for _ in range(steps):
        grad, hess = ridge * w, np.diag(ridge + 1e-6)
        for i in range(0, len(rows), CHUNK):
            r = rows[i:i + CHUNK]
            A = X[r]
            p = sigmoid(A @ w.astype("float32")).astype("float32")
            grad += A.T @ (p - y[r])
            hess += (A * (p * (1 - p))[:, None]).T @ A
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-5:
            break
    return w


def cross_validate(X, y, seed, penalties):
    """Returns {penalty: out-of-fold logits}. Every row is scored by a stacker that never saw it."""
    out = {p: np.zeros(len(y)) for p in penalties}
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X[:, :1], y):
        w = None
        for p in sorted(penalties, reverse=True):
            w = fit(X, y, tr, p, w)
            out[p][va] = X[va] @ w.astype("float32")
    return out


start = time.time()
bank = next(INPUT.rglob("members.csv")).parent
comp = next(INPUT.rglob("sample_submission.csv")).parent
y = (pd.read_csv(comp / "train.csv", usecols=["attrition"])["attrition"] == "Yes").to_numpy().astype("float32")
ids = pd.read_csv(comp / "test.csv", usecols=["id"])["id"]
members = pd.read_csv(bank / "members.csv")
members = members[(members["group"] == "shared") & members["in_stack"].astype(bool) & members["dup_of"].isna()]
members = members[~members["folds_check"].str.contains("mismatch|10-fold")]
excluded = members["name"].str.contains(EXCLUDED)
print("excluded:", int(excluded.sum()), members.loc[excluded, "name"].tolist())
members = members[~excluded]
names = members["name"].tolist()
folds5 = [v for _, v in StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)]
level2 = [n for n in names if "stack" in n.lower() or "blend" in n.lower()]
print("names suggesting a level-2 model:", level2)

own = {}
for path in sorted(INPUT.rglob("*.npz")):  # outputs of my own notebooks, as probabilities
    d = np.load(path, allow_pickle=False)
    if "oof" in d.files and path.stem in ("xgb_d3", "xgb_d5", "nn", "cat", "glm", "glm_boost"):
        a, b = d["oof"].astype("float64"), d["pt"].astype("float64")
        if path.stem not in ("glm", "glm_boost"):  # those two are already logits
            a, b = (np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6))) for v in (a, b))
        own[path.stem] = a, b
for stem in NEW:
    found = list(INPUT.rglob(f"{stem}_oof.npy"))
    if found:
        own[stem] = np.load(found[0], allow_pickle=False), np.load(found[0].with_name(f"{stem}_test.npy"), allow_pickle=False)
print("own models:", list(own))
columns = names + list(own)
X = np.ones((len(y), len(columns) + 1), "float32")
T = np.ones((len(ids), len(columns) + 1), "float32")
for j, name in enumerate(columns, 1):
    if name in own:
        a, b = own[name]
    else:
        a = np.load(bank / "oof" / f"{name}.npy", allow_pickle=False)
        b = np.load(bank / "test" / f"{name}.npy", allow_pickle=False)
    assert len(a) == len(y) and len(b) == len(ids) and np.isfinite(a).all() and np.isfinite(b).all(), name
    mean, sd = a.mean(dtype="float64"), a.std(dtype="float64")
    T[:, j] = (b - mean) / sd
    for v in folds5:  # each fold comes from a different model, so it gets its own scale
        X[v, j] = (a[v] - a[v].mean(dtype="float64")) / a[v].std(dtype="float64")
print(f"{len(names)} members | {members['original_author'].nunique()} authors | loaded in {time.time() - start:.0f} s", flush=True)


def report(label, z):
    print(f"{label}: AUC {roc_auc_score(y, z):.6f} | {time.time() - start:.0f} s", flush=True)


choice = {p: roc_auc_score(y, z) for p, z in cross_validate(X, y, 7, PENALTIES).items()}
print("split 7 all:", {p: round(float(a), 6) for p, a in choice.items()}, flush=True)
best = max(choice, key=choice.get)
public = np.arange(len(names) + 1)
report("split 42 strict public only", cross_validate(X[:, public], y, 42, [best])[best])
oof = cross_validate(X, y, 42, [best])[best]
report(f"split 42 STRICT STACK, penalty {best}", oof)
w = fit(X, y, np.arange(len(y)), best)
pred = sigmoid((T @ w.astype("float32")).astype("float64"))
np.savez_compressed("strict.npz", oof=oof.astype("float32"), pt=pred.astype("float32"))
pd.DataFrame({"id": ids, "attrition": pred}).to_csv("submission.csv", index=False)
members[["name", "original_author", "original_source", "licence"]].to_csv("credits.csv", index=False)
print(f"mean prediction {pred.mean():.4f} (train {y.mean():.4f})")
print("DONE", flush=True)
