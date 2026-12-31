"""Second level test: do trees or a small network correct the linear stack below? Nothing is submitted here.

Plus stack (best submission, CV 0.837765) plus the five-fold public models released since, and my GenTF-SS.

New groups, all on the shared StratifiedKFold(5, shuffle=True, random_state=42) split:
- dimitrios: Dimitrios Tsiakoulias, 23 models (CC0), fold file checked below
- goodpjw2008: GenTF members gtf_* (CC0)
- jindata: GenTF members gen_tf_* (CC0)
- vedant26s: GPT-2 with a fixed column order (CC BY 4.0), fold column checked below
- sofiya: Sofiya Maslennikova, our5_* only; her ten-fold our10_* models are left out (CC0)
- gentfss: my own semi-supervised generative transformers
Each file's OOF AUC must match its published value. Near-copies (r >= 0.9995) of a column already present are
dropped, the penalty is chosen on split 7, the gain must hold on splits 42 and 43, and must vanish when the new
columns are shuffled across rows.

The plus stack, as before:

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

wide, wide_sources = {}, {}


def add(group, name, oof, test, source, licence, expected=None):
    oof, test = np.asarray(oof, "float64").ravel(), np.asarray(test, "float64").ravel()
    assert len(oof) == len(y) and len(test) == len(ids) and np.isfinite(oof).all() and np.isfinite(test).all(), name
    if oof.min() >= 0 and oof.max() <= 1:  # probabilities; everything else is already a logit
        assert test.min() >= 0 and test.max() <= 1, name
        oof, test = logit(oof), logit(test)
    auc = roc_auc_score(y, oof)
    if expected is not None and abs(auc - expected) > 5e-6:
        print(f"skipped {name}: OOF AUC {auc:.6f}, published {expected:.6f}")
        return
    shift = abs(oof.mean() - test.mean()) / oof.std()
    print(f"{group}|{name}: OOF AUC {auc:.6f} | train/test mean shift {shift:.4f} sd")
    wide[f"{group}|{name}"] = oof, test
    wide_sources[f"{group}|{name}"] = (group, source, licence)


for stem in ["gentf_ss_rev", "gentf_ss_csv"]:
    d = np.load(next(INPUT.rglob(f"{stem}.npz")), allow_pickle=False)
    add("gentfss", stem, d["oof"], d["pt"], "kernel:yannickmagayane/s6e12-gentf-ss-t4", "own")

root = next(p for p in INPUT.rglob("oof_predictions.parquet") if (p.parent / "members.csv").exists()).parent
folds = np.load(root / "folds.npy", allow_pickle=False)
print("dimitrios split matches:", same_split(folds))
if same_split(folds):
    o, t = pd.read_parquet(root / "oof_predictions.parquet"), pd.read_parquet(root / "test_predictions.parquet")
    if "id" in o:
        assert (o["id"].to_numpy() == train_ids).all() and (t["id"].to_numpy() == ids.to_numpy()).all()
    for r in pd.read_csv(root / "members.csv").itertuples():
        if r.model_id in o and r.model_id in t:
            add("dimitrios", r.model_id, o[r.model_id], t[r.model_id],
                "dataset:dimitriostsiakoulias/s6e12-attrition-oof-test-predictions", "CC0", r.cv_auc)

published = {"gtf_e20_s11": 0.836833, "gtf_e20_s12": 0.836854, "gtf_e20_s13": 0.836834, "gtf_e20_s14": 0.836864,
             "gtf_big_s21": 0.836936, "gtf_big_s22": 0.83694, "gen_tf": 0.836225, "gen_tf_s1": 0.836238,
             "gen_tf_s2": 0.836358, "gen_tf_s3": 0.836218, "gen_tf_e20_s4": 0.836755, "gen_tf_e20_s5": 0.836659}
for stem, auc in published.items():
    f = next(INPUT.rglob(f"{stem}_oof.npy"))
    group = "goodpjw2008" if stem.startswith("gtf") else "jindata"
    source = "dataset:goodpjw2008/s6e12-attrition-series-artifacts" if group == "goodpjw2008" else "dataset:jinusun/s6e12-generative-field-token-oof"
    add(group, stem, np.load(f, allow_pickle=False), np.load(f.with_name(f"{stem}_test.npy"), allow_pickle=False), source, "CC0", auc)

o = pd.read_parquet(next(INPUT.rglob("gpt2_oof.parquet")))
t = pd.read_parquet(next(INPUT.rglob("gpt2_test.parquet")))
print("vedant26s split matches:", same_split(o["fold"]))
if same_split(o["fold"]):
    add("vedant26s", "gpt2_llr", o["gpt2_llr"], t["gpt2_llr"], "dataset:vedant26s/s6e12-gpt2-fixed-order-oof", "CC-BY-4.0")

f = next(p for p in INPUT.rglob("manifest.csv") if (p.parent / "our5_k12_xgb_bpe_pmi_d2_gpu_oof.npy").exists())
for r in pd.read_csv(f).itertuples():
    if r.folds == 5:
        add("sofiya", r.member, np.load(f.with_name(f"{r.member}_oof.npy"), allow_pickle=False),
            np.load(f.with_name(f"{r.member}_test.npy"), allow_pickle=False),
            "dataset:superduperspacezebra/s6e12-hier-pvte-bpe-pmi-tabm-oof", "CC0", r.oof_auc)
print(f"new columns loaded: {len(wide)}", flush=True)
own.update(wide)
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


base = np.arange(len(columns) - len(candidates) - len(wide) + 1)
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
wide_cols = []
for j in [j for j, name in enumerate(columns, 1) if name in wide]:  # near-copies of a column already kept
    r = np.abs(X[:, np.concatenate([plus[1:], wide_cols]).astype(int)].T @ X[:, j]) / len(y)
    if r.max() < 0.9995:
        wide_cols.append(j)
    else:
        print("near-copy dropped:", columns[j - 1], f"r={r.max():.5f}")
full = np.concatenate([plus, wide_cols]).astype(int)
print(f"plus {len(plus) - 1} columns, new models add {len(wide_cols)}: {[columns[j - 1] for j in wide_cols]}", flush=True)
choice = {p: roc_auc_score(y, z) for p, z in cross_validate(X[:, full], y, 7, PENALTIES).items()}
print("split 7, plus + new:", {p: round(float(a), 6) for p, a in choice.items()}, flush=True)
best = max(choice, key=choice.get)
z = cross_validate(X[:, full], y, 42, [best])[best]  # nested logits of the linear stack
w = fit(X[:, full], y, np.arange(len(y)), best)
zt = (T[:, full] @ w.astype("float32")).astype("float64")
np.savez_compressed("stack_logits.npz", oof=z.astype("float32"), pt=zt.astype("float32"))
report("split 42 linear stack", z)

import lightgbm as lgb
import torch
from torch import nn

raw = pd.concat([pd.read_csv(comp / "train.csv").drop(columns=["id", "attrition"]), pd.read_csv(comp / "test.csv").drop(columns="id")])
for c in raw.columns:
    if not pd.api.types.is_numeric_dtype(raw[c]):
        raw[c] = pd.factorize(raw[c], sort=True)[0]
F = raw.to_numpy("float32")[:len(y)]
spread = X[:, full[1:]].std(axis=1)  # disagreement between the models
F = np.column_stack([F, z, spread]).astype("float32")
F_control = np.column_stack([F[np.random.default_rng(0).permutation(len(y))][:, :-2], F[:, -2:]])
torch.manual_seed(0)


def boosted(A, tr, va):
    """Shallow trees that start from the linear stack's logit. Rounds fixed in advance."""
    params = dict(objective="binary", num_leaves=4, learning_rate=0.02, min_data_in_leaf=2000, lambda_l2=50,
                  feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0)
    model = lgb.train(params, lgb.Dataset(A[tr], y[tr], init_score=z[tr]), 200)
    return z[va] + model.predict(A[va], raw_score=True)


def network(tr, va):
    """Small network on all model logits, added to the linear stack's logit; its last layer starts at zero."""
    net = nn.Sequential(nn.Linear(len(full) - 1, 64), nn.SiLU(), nn.Dropout(0.3), nn.Linear(64, 1))
    nn.init.zeros_(net[3].weight), nn.init.zeros_(net[3].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.1)
    for _ in range(3):
        for b in np.array_split(np.random.default_rng(0).permutation(tr), len(tr) // 4096):
            out = net(torch.from_numpy(X[np.ix_(b, full[1:])]))[:, 0] + torch.from_numpy(z[b].astype("float32"))
            loss = nn.functional.binary_cross_entropy_with_logits(out, torch.from_numpy(y[b]))
            opt.zero_grad(), loss.backward(), opt.step()
    net.eval()
    with torch.no_grad():
        return z[va] + np.concatenate([net(torch.from_numpy(X[np.ix_(b, full[1:])]))[:, 0].numpy() for b in np.array_split(va, 20)])


for seed in (43, 44):
    preds = {k: np.zeros(len(y)) for k in ("trees", "trees, shuffled features", "network")}
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(F, y):
        preds["trees"][va] = boosted(F, tr, va)
        preds["trees, shuffled features"][va] = boosted(F_control, tr, va)
        preds["network"][va] = network(tr, va)
    preds["mean of trees and network"] = (preds["trees"] + preds["network"]) / 2
    for k, p in preds.items():
        print(f"split {seed} {k}: AUC {roc_auc_score(y, p):.6f} ({(roc_auc_score(y, p) - roc_auc_score(y, z)) * 1e5:+.2f}e-5) | {time.time() - start:.0f} s", flush=True)
print("DONE", flush=True)
