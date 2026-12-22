"""Strict stack plus public models released after the Super-Bank, kept only if they pass three checks.

Base: the strict stack (351 public five-fold models, two newer GIRAFFE models, my own six GPU models).
Candidates, each with the same StratifiedKFold(5, shuffle=True, random_state=42) split, checked below:
- next2060, "S6E12 OOF + test: GenTF, GPT-2, GLMBoost, RealMLP" (Apache 2.0), and the RealMLP output of
  yekenot's notebook that it redistributes (Apache 2.0): https://www.kaggle.com/datasets/next2060/s6e12-oof-judge
- noir1112, "S6E12 Attrition: OOF & Test Prediction Bank" (CC BY 4.0), the four models missing from the Super-Bank.
  Its logreg_stack is a level-2 model and is left out.
- lucifer19, DeepFM on value tokens (file declared CC0): https://www.kaggle.com/datasets/lucifer19/golden-signal-s6e12-members
Checks: the fold column must match the shared split, near-copies of a column already in the stack are dropped,
and the gain must hold on two splits (seeds 42 and 43) and vanish when the new columns' rows are shuffled.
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
bank = next(p.parent for p in INPUT.rglob("members.csv") if (p.parent / "oof").is_dir())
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


def logit(p):
    p = np.clip(np.asarray(p, "float64"), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def same_split(fold):
    """True when the file's fold column partitions the rows exactly like the shared split."""
    fold = np.asarray(fold)
    return all(len(np.unique(fold[v])) == 1 for v in folds5) and len(np.unique(fold)) == 5


train_ids = pd.read_csv(comp / "train.csv", usecols=["id"])["id"].to_numpy()
candidates, sources = {}, {}
judge = next(INPUT.rglob("base_oof.csv"), None)
if judge is not None:
    o, t = pd.read_csv(judge), pd.read_csv(judge.with_name("base_test.csv"))
    assert (o["id"].to_numpy() == train_ids).all() and (t["id"].to_numpy() == ids.to_numpy()).all()
    print("next2060 split matches:", same_split(o["fold"]))
    if same_split(o["fold"]):
        for c in ["gentf_fixed_bag4", "gentf_random", "gpt2", "realmlp", "glmboost"]:
            candidates[f"next2060_{c}"] = logit(o[c]), logit(t[c])  # gentf_fixed_bag4 is a rank in (0, 1)
            sources[f"next2060_{c}"] = ("next2060", "dataset:next2060/s6e12-oof-judge", "Apache-2.0")
    yo, yt = judge.with_name("yekenot_realmlp_oof.csv"), judge.with_name("yekenot_realmlp_test.csv")
    if yo.exists():
        a, b = pd.read_csv(yo), pd.read_csv(yt)
        a = a.set_index("id").loc[train_ids].iloc[:, -1]
        b = b.set_index("id").loc[ids].iloc[:, -1]
        candidates["yekenot_realmlp_v2"] = logit(a), logit(b)
        sources["yekenot_realmlp_v2"] = ("yekenot", "kernel:yekenot/ps-s6-e12-realmlp-pytabkit via next2060/s6e12-oof-judge", "Apache-2.0")
for name in ["glm_stair", "glm_te", "lgb4_raw", "lgb4_te"]:
    f = next(INPUT.rglob(f"oof_{name}.csv"), None)
    if f is None:
        continue
    o = pd.read_csv(f).set_index("id").loc[train_ids]
    t = pd.read_csv(f.with_name(f"test_{name}.csv")).set_index("id").loc[ids]
    ok = same_split(o["fold"])
    print(f"noir1112 {name} split matches:", ok)
    if ok:
        candidates[f"noir1112_{name}"] = logit(o["pred"]), logit(t["pred"])
        sources[f"noir1112_{name}"] = ("noir1112", "dataset:noir1112/s6e12-attrition-oof-and-test-prediction-bank", "CC-BY-4.0")
f = next(INPUT.rglob("own_dfm_s0_oof.npy"), None)
if f is not None:
    candidates["lucifer19_dfm_s0"] = np.load(f).astype("float64"), np.load(f.with_name("own_dfm_s0_test.npy")).astype("float64")
    sources["lucifer19_dfm_s0"] = ("lucifer19", "dataset:lucifer19/golden-signal-s6e12-members", "CC0 (file notice)")
for k, (a, b) in candidates.items():
    print(f"candidate {k}: OOF AUC {roc_auc_score(y, a):.5f}")
own.update(candidates)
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


base = np.arange(len(columns) - len(candidates) + 1)
new_cols = [j for j, name in enumerate(columns, 1) if name in candidates]
keep = []
for j in new_cols:  # drop near-copies of a column already in the stack
    r = (X[:, base[1:]].T @ X[:, j]) / len(y)
    if r.max() < 0.9995:
        keep.append(j)
    else:
        print("near-copy dropped:", columns[j - 1], f"r={r.max():.5f}")
plus = np.concatenate([base, keep])
print(f"base {len(base) - 1} columns, plus {len(keep)} new: {[columns[j - 1] for j in keep]}", flush=True)
choice = {p: roc_auc_score(y, z) for p, z in cross_validate(X[:, plus], y, 7, PENALTIES).items()}
print("split 7, plus:", {p: round(float(a), 6) for p, a in choice.items()}, flush=True)
best = max(choice, key=choice.get)
scores = {}
for seed in (42, 43):
    for label, cols in (("base", base), ("plus", plus)):
        scores[label, seed] = roc_auc_score(y, cross_validate(X[:, cols], y, seed, [best])[best])
        print(f"split {seed} {label}: AUC {scores[label, seed]:.6f} | {time.time() - start:.0f} s", flush=True)
for group in sorted({columns[j - 1].split("_")[0] for j in keep}):
    cols = np.concatenate([base, [j for j in keep if columns[j - 1].startswith(group)]])
    print(f"split 42 base + {group}: AUC {roc_auc_score(y, cross_validate(X[:, cols], y, 42, [best])[best]):.6f}", flush=True)
shuffled = X.copy()
perm = np.random.default_rng(0).permutation(len(y))
shuffled[:, keep] = X[perm][:, keep]
control = roc_auc_score(y, cross_validate(shuffled[:, plus], y, 42, [best])[best])
print(f"split 42 control, new columns shuffled: AUC {control:.6f}", flush=True)
gain = [scores["plus", s] - scores["base", s] for s in (42, 43)]
passed = min(gain) > 0 and control <= scores["base", 42] + 2e-6
print("gains (1e-5 AUC):", [round(g * 1e5, 2) for g in gain], "| control gain:", round((control - scores["base", 42]) * 1e5, 2), "| passed:", passed)
cols = plus if passed else base
w = fit(X[:, cols], y, np.arange(len(y)), best)
pred = sigmoid((T[:, cols] @ w.astype("float32")).astype("float64"))
np.savez_compressed("plus.npz", pt=pred.astype("float32"))
pd.DataFrame({"id": ids, "attrition": pred}).to_csv("submission.csv", index=False)
credits = members[["name", "original_author", "original_source", "licence"]]
extra = pd.DataFrame([(columns[j - 1], *sources[columns[j - 1]]) for j in keep], columns=credits.columns)
pd.concat([credits, extra]).to_csv("credits.csv", index=False)
print(f"submission from {'plus' if passed else 'base'} stack, penalty {best}; mean prediction {pred.mean():.4f} (train {y.mean():.4f})")
print("DONE", flush=True)
