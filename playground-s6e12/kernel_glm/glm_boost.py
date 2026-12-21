"""Additive model with one effect per value and per binned pair, then shallow XGBoost started from its logit.

Same five folds as src/cv.py. The logit given to the trees for a training row always comes from a model
that did not see that row (five inner folds). Penalties are chosen inside the training rows of fold 0.
"""
import os
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

SMOKE = bool(os.environ.get("SMOKE"))  # quick local check on a sample, on CPU
DEV = "cpu" if SMOKE else "cuda"
INPUT = Path(os.environ.get("DATA_ROOT", "/kaggle/input"))
nrows = 8000 if SMOKE else None
comp = next(INPUT.rglob("train.csv")).parent
train, test = pd.read_csv(comp / "train.csv", nrows=nrows), pd.read_csv(comp / "test.csv", nrows=nrows)
y = (train.pop("attrition") == "Yes").to_numpy().astype("float32")
full = pd.concat([train, test], ignore_index=True).drop(columns="id")
n, Y = len(train), torch.tensor(y, device=DEV)

# Exact values, ordered quantile bins (numeric only) and coarse bins for pairs. No target involved.
exact, ordered, coarse = [], [], []
for c in full.columns:
    numeric = pd.api.types.is_numeric_dtype(full[c]) and full[c].dtype != bool
    exact.append(np.unique(full[c] if numeric else full[c].astype(str), return_inverse=True)[1])
    if numeric:
        ordered.append(pd.qcut(full[c], 100, labels=False, duplicates="drop").to_numpy())
        coarse.append(pd.qcut(full[c], 10, labels=False, duplicates="drop").to_numpy())
    else:
        coarse.append(exact[-1])
pairs = [a * (b.max() + 1) + b for a, b in combinations(coarse, 2)]


def pack(cols):
    """Shift each column's codes so that all columns index one shared parameter vector."""
    sizes = [int(c.max()) + 1 for c in cols]
    shift = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    codes = np.stack([c + s for c, s in zip(cols, shift, strict=True)], 1).astype("int32")
    return torch.tensor(codes, device=DEV), sum(sizes), sizes


E, nE, _ = pack(exact)
S, nS, sizesS = pack(ordered)
P, nP, _ = pack(pairs)
print(f"{nE} values | {nS} steps | {nP} pair cells from {len(pairs)} pairs", flush=True)


def logit(w, rows, chunk=100_000):
    e, p = w[1:1 + nE], w[1 + nE + nS:]
    steps = torch.split(w[1 + nE:1 + nE + nS], sizesS)
    s = torch.cat([torch.cumsum(part, 0) for part in steps])  # ordered effects vary smoothly
    return torch.cat([w[0] + e[E[r]].sum(1) + s[S[r]].sum(1) + p[P[r]].sum(1) for r in torch.split(rows, chunk)])


def fit_glm(rows, lam, iters=15 if SMOKE else 120):
    """L2-penalised logistic regression solved with LBFGS. `lam` = penalties for values, steps and pairs."""
    rows = torch.as_tensor(rows, device=DEV)
    target = Y[rows]
    ridge = torch.cat([torch.full((k,), float(v), device=DEV) for k, v in ((1, 0), (nE, lam[0]), (nS, lam[1]), (nP, lam[2]))])
    scale = 1 / torch.sqrt(ridge + 1)  # simple preconditioning
    scale[0] = 0.01
    u = torch.zeros(1 + nE + nS + nP, device=DEV)
    u[0] = torch.logit(target.mean()) / scale[0]
    u.requires_grad_(True)
    opt = torch.optim.LBFGS([u], max_iter=iters, history_size=20, line_search_fn="strong_wolfe", tolerance_change=1e-10)

    def closure():
        opt.zero_grad()
        total = 0.0
        for idx in torch.split(torch.arange(len(rows), device=DEV), 100_000):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit(u * scale, rows[idx]), target[idx], reduction="sum")
            loss.backward()
            total += loss.detach()
        penalty = (ridge * (u * scale) ** 2).sum() / 2
        penalty.backward()
        return total + penalty.detach()

    opt.step(closure)
    return (u * scale).detach()


@torch.no_grad()
def predict(w, rows):
    return logit(w, torch.as_tensor(rows, device=DEV)).cpu().numpy()


start = time.time()
splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y))
fit_rows, check_rows = train_test_split(splits[0][0], test_size=0.2, random_state=7, stratify=y[splits[0][0]])
best, best_auc = None, 0.0
for lam in [(100, 100, 10000), (100, 100, 30000), (100, 100, 100000), (300, 300, 30000), (30, 100, 30000)]:
    score = roc_auc_score(y[check_rows], predict(fit_glm(fit_rows, lam), check_rows))
    print(f"penalties {lam} | inner AUC {score:.5f} | {time.time() - start:.0f} s", flush=True)
    if score > best_auc:
        best, best_auc = lam, score
print("chosen penalties:", best, flush=True)

trees = full.copy()
for c in trees.columns:
    if not pd.api.types.is_numeric_dtype(trees[c]) or trees[c].dtype == bool:
        trees[c] = trees[c].astype(str).astype("category")


def matrix(rows, margin, label=None):
    data = trees.iloc[rows].assign(glm=margin[rows])
    return xgb.DMatrix(data, label=label, base_margin=margin[rows], enable_categorical=True)


PARAMS = dict(objective="binary:logistic", eval_metric="auc", max_depth=3, eta=0.03, subsample=0.8, colsample_bytree=0.4,
              min_child_weight=50, reg_lambda=20, tree_method="hist", device=DEV, seed=42)
out = {k: (np.zeros(n), np.zeros(len(full) - n)) for k in ("glm", "glm_boost")}
for f, (tr, va) in enumerate(splits):
    margin = predict(fit_glm(tr, best), np.arange(len(full)))
    out["glm"][0][va] = margin[va]
    out["glm"][1][:] += margin[n:] / 5
    inner = margin.copy()
    for a, b in StratifiedKFold(5, shuffle=True, random_state=100 + f).split(tr, y[tr]):
        inner[tr[b]] = predict(fit_glm(tr[a], best), tr[b])
    dva = matrix(va, margin, y[va])
    booster = xgb.train(PARAMS, matrix(tr, inner, y[tr]), 30 if SMOKE else 4000, evals=[(dva, "va")],
                        early_stopping_rounds=150, verbose_eval=False)
    rounds = (0, booster.best_iteration + 1)
    out["glm_boost"][0][va] = booster.predict(dva, output_margin=True, iteration_range=rounds)
    out["glm_boost"][1][:] += booster.predict(matrix(np.arange(n, len(full)), margin), output_margin=True, iteration_range=rounds) / 5
    print(f"fold {f} | glm {roc_auc_score(y[va], margin[va]):.5f} | glm_boost {roc_auc_score(y[va], out['glm_boost'][0][va]):.5f}"
          f" | {rounds[1]} trees | {time.time() - start:.0f} s", flush=True)
for name, (oof, pt) in out.items():
    print(f"{name} out-of-fold AUC {roc_auc_score(y, oof):.5f}", flush=True)
    np.savez_compressed(f"{name}.npz", oof=oof.astype("float32"), pt=pt.astype("float32"))
print("DONE", flush=True)
