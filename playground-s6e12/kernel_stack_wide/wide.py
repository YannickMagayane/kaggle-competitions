"""Wide stack: the "plus" stack (best submission, CV 0.837765) plus 31 public CC0 models it does not hold yet.

The 31 come from two datasets, both CC0 1.0 and both on StratifiedKFold(5, shuffle=True, random_state=42):
- goodpjw2008, "S6E12 attrition series artifacts" (26 models: generative transformers, LightGBM/XGBoost on
  per-value target encoding, RealMLP on tokens, GAM-start boosting, token transformer):
  https://www.kaggle.com/datasets/goodpjw2008/s6e12-attrition-series-artifacts
- Areeb Ali, "S6E12 screened GA2M token RealMLP OOF" (5 GAMs with different penalties):
  https://www.kaggle.com/datasets/areebbb/s6e12-screened-ga2m-token-realmlp-oof
They were found missing by comparing our bank with goodpjw2008's public "Part 4" notebook (265 members).
Checks on the 31, on top of those of the plus stack: each file's OOF AUC must match the AUC its author states
(otherwise the file changed or rows are misaligned), near-copies (r >= 0.9995) of a column already present are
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

# (name, dataset folder, OOF file, test file, OOF AUC stated by the author, author); all CC0-1.0
WIDE = [
    ('cat_te_d6', 's6e12-attrition-series-artifacts', 'cat_te_d6_oof.npy', 'cat_te_d6_full.npy', 0.836103, 'goodpjw2008'),
    ('gamb_l3_r', 's6e12-attrition-series-artifacts', 'gamb_l3_r_oof.npy', 'gamb_l3_r_full.npy', 0.836253, 'goodpjw2008'),
    ('gamb_l4', 's6e12-attrition-series-artifacts', 'gamb_l4_oof.npy', 'gamb_l4_test.npy', 0.836255, 'goodpjw2008'),
    ('glm_nb256', 's6e12-attrition-series-artifacts', 'glm_nb256_oof.npy', 'glm_nb256_test.npy', 0.833469, 'goodpjw2008'),
    ('lgb_base', 's6e12-attrition-series-artifacts', 'lgb_base_oof.npy', 'lgb_base_test.npy', 0.835787, 'goodpjw2008'),
    ('lgb_te_l31', 's6e12-attrition-series-artifacts', 'lgb_te_l31_oof.npy', 'lgb_te_l31_test.npy', 0.836002, 'goodpjw2008'),
    ('lgb_te_l3_cs8', 's6e12-attrition-series-artifacts', 'lgb_te_l3_cs8_oof.npy', 'lgb_te_l3_cs8_full.npy', 0.83647, 'goodpjw2008'),
    ('lgb_te_l3_lr03', 's6e12-attrition-series-artifacts', 'lgb_te_l3_lr03_oof.npy', 'lgb_te_l3_lr03_full.npy', 0.836527, 'goodpjw2008'),
    ('lgb_te_l3_r', 's6e12-attrition-series-artifacts', 'lgb_te_l3_r_oof.npy', 'lgb_te_l3_r_full.npy', 0.83648, 'goodpjw2008'),
    ('lgb_te_l4', 's6e12-attrition-series-artifacts', 'lgb_te_l4_oof.npy', 'lgb_te_l4_test.npy', 0.836319, 'goodpjw2008'),
    ('lgb_te_l4_r', 's6e12-attrition-series-artifacts', 'lgb_te_l4_r_oof.npy', 'lgb_te_l4_r_full.npy', 0.836428, 'goodpjw2008'),
    ('lgb_tok_te_l4', 's6e12-attrition-series-artifacts', 'lgb_tok_te_l4_oof.npy', 'lgb_tok_te_l4_test.npy', 0.836349, 'goodpjw2008'),
    ('realmlp_tok_s1', 's6e12-attrition-series-artifacts', 'realmlp_tok_s1_oof.npy', 'realmlp_tok_s1_test.npy', 0.83617, 'goodpjw2008'),
    ('realmlp_tok_te', 's6e12-attrition-series-artifacts', 'realmlp_tok_te_oof.npy', 'realmlp_tok_te_test.npy', 0.836393, 'goodpjw2008'),
    ('realmlp_tok_te_e8', 's6e12-attrition-series-artifacts', 'realmlp_tok_te_e8_oof.npy', 'realmlp_tok_te_e8_full.npy', 0.836194, 'goodpjw2008'),
    ('realmlp_tok_te_s1', 's6e12-attrition-series-artifacts', 'realmlp_tok_te_s1_oof.npy', 'realmlp_tok_te_s1_test.npy', 0.836406, 'goodpjw2008'),
    ('realmlp_tokcat', 's6e12-attrition-series-artifacts', 'realmlp_tokcat_oof.npy', 'realmlp_tokcat_test.npy', 0.835792, 'goodpjw2008'),
    ('toktf_v1', 's6e12-attrition-series-artifacts', 'toktf_v1_oof.npy', 'toktf_v1_test.npy', 0.833954, 'goodpjw2008'),
    ('toktf_v2', 's6e12-attrition-series-artifacts', 'toktf_v2_oof.npy', 'toktf_v2_test.npy', 0.833874, 'goodpjw2008'),
    ('xgb_te_d3_s1', 's6e12-attrition-series-artifacts', 'xgb_te_d3_s1_oof.npy', 'xgb_te_d3_s1_full.npy', 0.836476, 'goodpjw2008'),
    ('gtf_e20_s11', 's6e12-attrition-series-artifacts', 'gtf_e20_s11_oof.npy', 'gtf_e20_s11_test.npy', 0.836833, 'goodpjw2008'),
    ('gtf_e20_s12', 's6e12-attrition-series-artifacts', 'gtf_e20_s12_oof.npy', 'gtf_e20_s12_test.npy', 0.836854, 'goodpjw2008'),
    ('gtf_e20_s13', 's6e12-attrition-series-artifacts', 'gtf_e20_s13_oof.npy', 'gtf_e20_s13_test.npy', 0.836834, 'goodpjw2008'),
    ('gtf_e20_s14', 's6e12-attrition-series-artifacts', 'gtf_e20_s14_oof.npy', 'gtf_e20_s14_test.npy', 0.836864, 'goodpjw2008'),
    ('gtf_big_s21', 's6e12-attrition-series-artifacts', 'gtf_big_s21_oof.npy', 'gtf_big_s21_test.npy', 0.836936, 'goodpjw2008'),
    ('gtf_big_s22', 's6e12-attrition-series-artifacts', 'gtf_big_s22_oof.npy', 'gtf_big_s22_test.npy', 0.83694, 'goodpjw2008'),
    ('gam_c0.03', 's6e12-screened-ga2m-token-realmlp-oof', 'oof_gam_c0.03.npy', 'test_gam_c0.03.npy', 0.83469, 'Areeb Ali'),
    ('gam_c0.003', 's6e12-screened-ga2m-token-realmlp-oof', 'oof_gam_c0.003.npy', 'test_gam_c0.003.npy', 0.830139, 'Areeb Ali'),
    ('gam_c0.1', 's6e12-screened-ga2m-token-realmlp-oof', 'oof_gam_c0.1.npy', 'test_gam_c0.1.npy', 0.834969, 'Areeb Ali'),
    ('gam_c0.01', 's6e12-screened-ga2m-token-realmlp-oof', 'oof_gam_c0.01.npy', 'test_gam_c0.01.npy', 0.833658, 'Areeb Ali'),
    ('gam_c0.3', 's6e12-screened-ga2m-token-realmlp-oof', 'oof_gam_c0.3.npy', 'test_gam_c0.3.npy', 0.83497, 'Areeb Ali'),
]


def to_logit(v):
    """Probabilities become logits; files already on a logit scale (GenTF likelihood ratios) are kept."""
    v = np.asarray(v, "float64")
    return logit(v) if v.min() >= 0 and v.max() <= 1 else v


wide, wide_sources = {}, {}
for name, dataset, oof_file, test_file, stated, author in WIDE:
    found = [p for p in INPUT.rglob(oof_file) if dataset in str(p)]
    if not found:
        print("wide member not found:", name)
        continue
    a = to_logit(np.load(found[0], allow_pickle=False))
    b = to_logit(np.load(found[0].with_name(test_file), allow_pickle=False))
    auc = roc_auc_score(y, a)
    if abs(auc - stated) > 2e-5:  # the file is not the one its author measured
        print(f"wide member {name} dropped: OOF AUC {auc:.6f}, stated {stated:.6f}")
        continue
    key = f"{author.split()[0].lower()}_{name}"
    wide[key] = a, b
    wide_sources[key] = (author, f"dataset:{dataset}", "CC0-1.0")
print(f"wide candidates loaded: {len(wide)} of {len(WIDE)}", flush=True)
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
print(f"plus {len(plus) - 1} columns, wide adds {len(wide_cols)}: {[columns[j - 1] for j in wide_cols]}", flush=True)
choice = {p: roc_auc_score(y, z) for p, z in cross_validate(X[:, full], y, 7, PENALTIES).items()}
print("split 7, wide:", {p: round(float(a), 6) for p, a in choice.items()}, flush=True)
best = max(choice, key=choice.get)
scores = {}
for seed in (42, 43):
    for label, cols in (("plus", plus), ("wide", full)):
        scores[label, seed] = roc_auc_score(y, cross_validate(X[:, cols], y, seed, [best])[best])
        print(f"split {seed} {label}: AUC {scores[label, seed]:.6f} | {time.time() - start:.0f} s", flush=True)
for group in sorted({columns[j - 1].split("_")[0] for j in wide_cols}):
    cols = np.concatenate([plus, [j for j in wide_cols if columns[j - 1].startswith(group + "_")]]).astype(int)
    print(f"split 42 plus + {group}: AUC {roc_auc_score(y, cross_validate(X[:, cols], y, 42, [best])[best]):.6f}", flush=True)
shuffled = X.copy()
perm = np.random.default_rng(0).permutation(len(y))
shuffled[:, wide_cols] = X[perm][:, wide_cols]
control = roc_auc_score(y, cross_validate(shuffled[:, full], y, 42, [best])[best])
print(f"split 42 control, wide columns shuffled: AUC {control:.6f} ({(control - scores['plus', 42]) * 1e5:+.2f}e-5)", flush=True)
gain = [scores["wide", s] - scores["plus", s] for s in (42, 43)]
passed = min(gain) > 0 and control <= scores["plus", 42] + 2e-6
print("gains (1e-5 AUC):", [round(g * 1e5, 2) for g in gain], "| passed:", passed)
cols = full if passed else plus
w = fit(X[:, cols], y, np.arange(len(y)), best)
print("weights of the wide columns:", {columns[j - 1]: round(float(w[list(cols).index(j)]), 4) for j in wide_cols} if passed else "-")
pred = sigmoid((T[:, cols] @ w.astype("float32")).astype("float64"))
np.savez_compressed("wide.npz", pt=pred.astype("float32"))
pd.DataFrame({"id": ids, "attrition": pred}).to_csv("submission.csv", index=False)
credits = members[["name", "original_author", "original_source", "licence"]]
sources.update(wide_sources)
extra = pd.DataFrame([(columns[j - 1], *sources[columns[j - 1]]) for j in list(keep) + (wide_cols if passed else [])],
                     columns=credits.columns)
pd.concat([credits, extra]).to_csv("credits.csv", index=False)
print(f"submission from {'wide' if passed else 'plus'} stack, penalty {best}; mean prediction {pred.mean():.4f} (train {y.mean():.4f})")
print("DONE", flush=True)
