"""Neural network and CatBoost on GPU, same five folds as src/cv.py."""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import nn

SEED = 42
SMOKE = bool(os.environ.get("SMOKE"))  # quick local check on a sample, on CPU
device = "cpu" if SMOKE else "cuda"
root = Path(os.environ.get("DATA_ROOT", "/kaggle/input"))
data = next(p for p in root.rglob("train.csv") if "s6e12" in str(p)).parent
nrows = 6000 if SMOKE else None
train, test = pd.read_csv(data / "train.csv", nrows=nrows), pd.read_csv(data / "test.csv", nrows=nrows)
y = (train.pop("attrition") == "Yes").to_numpy().astype("float32")
X, T = train.drop(columns="id"), test.drop(columns="id")
num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and X[c].dtype != bool]
cat = [c for c in X.columns if c not in num]
splits = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))

# Integer codes for categories, piecewise linear encoding for numbers (quantiles, without the target)
cat_codes, cards = [], []
for c in cat:
    codes, levels = pd.factorize(pd.concat([X[c], T[c]]).astype(str), sort=True)
    cat_codes.append(codes)
    cards.append(len(levels))
C = torch.tensor(np.stack(cat_codes, 1), device=device)
both = pd.concat([X[num], T[num]]).to_numpy("float32")
BINS = 24
pieces = []
for j in range(len(num)):
    edges = np.unique(np.quantile(both[:, j], np.linspace(0, 1, BINS + 1)))
    enc = np.zeros((len(both), BINS), "float32")
    enc[:, :len(edges) - 1] = np.clip((both[:, [j]] - edges[:-1]) / np.diff(edges), 0, 1)
    pieces.append(enc)
N = torch.tensor(np.stack(pieces, 1), device=device)
Y = torch.tensor(y, device=device)
n = len(X)


class Net(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(len(num), BINS, d) * 0.05)
        self.bias = nn.Parameter(torch.zeros(len(num), d))
        self.embs = nn.ModuleList(nn.Embedding(k, d) for k in cards)
        width = d * (len(num) + len(cards))
        self.linear = nn.Linear(width, 1)
        self.mlp = nn.Sequential(
            nn.Linear(width, 384), nn.SiLU(), nn.Dropout(0.3),
            nn.Linear(384, 192), nn.SiLU(), nn.Dropout(0.3), nn.Linear(192, 1))

    def forward(self, xn, xc):
        a = torch.einsum("bfk,fkd->bfd", xn, self.weight) + self.bias
        b = torch.stack([e(xc[:, i]) for i, e in enumerate(self.embs)], 1)
        z = torch.cat([a, b], 1).flatten(1)
        return (self.linear(z) + self.mlp(z)).squeeze(1)


def train_net(tr, seed, epochs=2 if SMOKE else 14, bs=2048):
    torch.manual_seed(seed)
    net = Net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    tr = torch.tensor(tr, device=device)
    steps = epochs * (len(tr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.15)
    for _ in range(epochs):
        net.train()
        perm = tr[torch.randperm(len(tr), device=device)]
        for i in range(len(tr) // bs):
            idx = perm[i * bs:(i + 1) * bs]
            loss = nn.functional.binary_cross_entropy_with_logits(net(N[idx], C[idx]), Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(net(N[i:i + 16384], C[i:i + 16384])) for i in range(0, len(N), 16384)]).cpu().numpy()


def fold_nn(tr, va):
    return np.mean([train_net(tr, SEED + s) for s in range(1 if SMOKE else 3)], axis=0)


CX = pd.concat([X, T], ignore_index=True)
CX[cat] = CX[cat].astype(str)


def fold_cat(tr, va):
    gpu = {} if SMOKE else dict(task_type="GPU", devices="0")
    model = CatBoostClassifier(iterations=50 if SMOKE else 5000, learning_rate=0.06, depth=5, l2_leaf_reg=10,
                               eval_metric="AUC", od_type="Iter", od_wait=200, cat_features=cat,
                               random_seed=SEED, verbose=False, allow_writing_files=False, **gpu)
    model.fit(CX.iloc[tr], y[tr], eval_set=(CX.iloc[va], y[va]))
    return model.predict_proba(CX)[:, 1]


for name, run in {"nn": fold_nn, "cat": fold_cat}.items():
    oof, pt = np.zeros(n), np.zeros(len(T))
    for f, (tr, va) in enumerate(splits):
        start = time.time()
        p = run(tr, va)
        oof[va] = p[va]
        pt += p[n:] / 5
        print(f"{name} fold {f} | AUC {roc_auc_score(y[va], p[va]):.5f} | {time.time() - start:.0f} s", flush=True)
    print(f"{name} out-of-fold AUC {roc_auc_score(y, oof):.5f}", flush=True)
    np.savez_compressed(f"{name}.npz", oof=oof.astype("float32"), pt=pt.astype("float32"))
print("DONE", flush=True)
