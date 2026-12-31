"""Semi-supervised generative transformer (GenTF-SS): GenTF that also learns from rows whose label it never sees.

GenTF (kernel_gentf/) learns p(row | label) on the training rows of each fold and scores a row with Bayes' rule.
The test rows, and the held-out rows of the fold, were written by the same synthetic generator: their labels are
unknown, but their structure is free information. Here each training step also takes a batch of those unlabeled
rows and maximises their marginal likelihood, log sum_y p(y) p(row | y), so the label is summed out and never used.

- Unlabeled pool of fold k: all test rows plus the held-out rows of fold k (transductive, no label is read).
- Labeled loss as in GenTF; unlabeled loss weighted by UNLABELED_WEIGHT; both divided by the number of tokens.
- Fixed number of epochs, no early stopping, same five folds as src/cv.py: no OOF prediction is tuned on its fold.
- Fixed token orders (rev, csv), which a fixed order factorises differently from random-order public models.

Base: my GenTF (kernel_gentf/), itself built on jinusun's generative model and next2060's token scheme (Apache 2.0).
"""
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import nn

SMOKE = Path("SMOKE").exists() or bool(os.environ.get("SMOKE"))
SEED, FOLDS = 42, 5
EPOCHS = 1 if SMOKE else int(os.environ.get("EPOCHS", 16))
BATCH, LR, WIDTH, LAYERS, HEADS = 1024, 1e-3, 192, 4, 6
SCORE_ORDERS = 2 if SMOKE else 8  # random-order variant: orders averaged at scoring time
BUDGET_H = 11.0  # Kaggle stops GPU sessions at 12 hours
VARIANTS = os.environ.get("VARIANTS", "rev,csv").split(",")
UNLABELED_BATCH, UNLABELED_WEIGHT = 512, 1.0
device = "cuda" if torch.cuda.is_available() else "cpu"
start = time.time()
torch.manual_seed(SEED)
np.random.seed(SEED)

root = Path(os.environ.get("DATA_ROOT", "/kaggle/input"))
data = next(p for p in root.rglob("train.csv") if "s6e12" in str(p)).parent
nrows = 20000 if SMOKE else None
train, test = pd.read_csv(data / "train.csv", nrows=nrows), pd.read_csv(data / "test.csv", nrows=nrows)
y = (train.pop("attrition") == "Yes").to_numpy().astype("int64")
X, T = train.drop(columns="id"), test.drop(columns="id")
both = pd.concat([X, T], ignore_index=True)


def tokenize(frame):
    """Returns (columns of integer codes, their names). Codes are shared by train and test."""
    cols, names = [], []
    for c in frame.columns:
        s = frame[c]
        if c == "monthly_income":
            v = s.to_numpy("int64")
            parts = [(f"{c}:hundreds", v // 100), (f"{c}:units", v % 100)]
        elif pd.api.types.is_float_dtype(s):
            tenths = np.round(s.to_numpy("float64") * 10).astype("int64")  # first decimal; a second one is dropped
            parts = [(f"{c}:int", tenths // 10), (f"{c}:dec", tenths % 10)]
        else:
            parts = [(c, s.astype(str).to_numpy())]
        for name, values in parts:
            codes, _ = pd.factorize(values, sort=True)
            cols.append(codes.astype("int64"))
            names.append(name)
    return np.stack(cols, 1), names


codes, names = tokenize(both)
cards = codes.max(0) + 1
offsets = np.concatenate([[2], 2 + np.cumsum(cards)[:-1]])  # tokens 0 and 1 are the labels
G = codes + offsets  # global token ids
VOCAB, L = int(2 + cards.sum()), G.shape[1]
print(f"{L} tokens per row, vocabulary {VOCAB}, device {device}, epochs {EPOCHS}", flush=True)
Gtr = torch.tensor(G[:len(X)], device=device)
Gte = torch.tensor(G[len(X):], device=device)
Y = torch.tensor(y, device=device)
col_of = torch.zeros(VOCAB, dtype=torch.long, device=device)  # column of each token, for the output mask
for j in range(L):
    col_of[offsets[j]:offsets[j] + cards[j]] = j
col_of[:2] = -1
mask = torch.full((L, VOCAB), float("-inf"), device=device)  # mask[j]: only tokens of column j are allowed
for j in range(L):
    mask[j, offsets[j]:offsets[j] + cards[j]] = 0


class GenTF(nn.Module):
    """Input at step i: token i (label first) + its column + the column to predict next + position."""

    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, WIDTH)
        self.col = nn.Embedding(L + 1, WIDTH)  # index L: the label slot
        self.nxt = nn.Embedding(L, WIDTH)
        self.pos = nn.Embedding(L + 1, WIDTH)
        layer = nn.TransformerEncoderLayer(WIDTH, HEADS, 4 * WIDTH, dropout=0.1, batch_first=True, norm_first=True, activation="gelu")
        self.body = nn.TransformerEncoder(layer, LAYERS)
        self.norm = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, VOCAB)
        self.register_buffer("causal", nn.Transformer.generate_square_subsequent_mask(L), persistent=False)

    def forward(self, label, rows, order):
        """label (B,), rows (B, L) global ids, order (B, L) column order. Returns log p(row | label), shape (B,)."""
        B = rows.shape[0]
        seq = torch.gather(rows, 1, order)  # tokens in reading order
        inp = torch.cat([label[:, None], seq[:, :-1]], 1)  # predict seq[i] from label and seq[:i]
        inp_col = torch.cat([torch.full((B, 1), L, device=rows.device), order[:, :-1]], 1)
        h = self.tok(inp) + self.col(inp_col) + self.nxt(order) + self.pos.weight[:L][None]
        h = self.norm(self.body(h, mask=self.causal, is_causal=True))
        logits = self.head(h) + mask[order]  # (B, L, VOCAB), only the next column's tokens
        logp = torch.log_softmax(logits.float(), -1)
        return logp.gather(2, seq[..., None]).squeeze(-1).sum(1)


def orders_for(variant, n, gen):
    base = torch.arange(L, device=device)
    if variant == "csv":
        return base.expand(n, L)
    if variant == "rev":
        return base.flip(0).expand(n, L)
    return torch.argsort(torch.rand(n, L, device=device, generator=gen), 1)


@torch.no_grad()
def score(model, rows, variant, gen):
    """Mean over orders of log p(row | 1) - log p(row | 0). The prior is added by the caller."""
    model.eval()
    reps = SCORE_ORDERS if variant == "random" else 1
    out = torch.zeros(len(rows), device=device)
    for _ in range(reps):
        for i in range(0, len(rows), 4096):
            r = rows[i:i + 4096]
            o = orders_for(variant, len(r), gen)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                one = model(torch.ones(len(r), dtype=torch.long, device=device), r, o)
                zero = model(torch.zeros(len(r), dtype=torch.long, device=device), r, o)
            out[i:i + 4096] += (one - zero).float()
    return (out / reps).cpu().numpy()


def marginal_logp(model, rows, order, log_prior):
    """log p(row) = logsumexp_y [log p(y) + log p(row | y)]: the label is summed out."""
    n = len(rows)
    one = model(torch.ones(n, dtype=torch.long, device=device), rows, order) + log_prior[1]
    zero = model(torch.zeros(n, dtype=torch.long, device=device), rows, order) + log_prior[0]
    return torch.logaddexp(one, zero)


def train_fold(variant, tr, unlabeled, seed):
    gen = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    model = GenTF().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * math.ceil(len(tr) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    tr = torch.tensor(tr, device=device)
    pool = unlabeled  # (N, L) global ids of rows whose label is never read
    rate = Y[tr].float().mean()
    log_prior = torch.log(torch.stack([1 - rate, rate]))
    for epoch in range(EPOCHS):
        model.train()
        perm = tr[torch.randperm(len(tr), device=device, generator=gen)]
        total = 0.0
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            o = orders_for(variant, len(b), gen)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                loss = -model(Y[b], Gtr[b], o).mean() / L
                u = pool[torch.randint(len(pool), (UNLABELED_BATCH,), device=device, generator=gen)]
                ou = orders_for(variant, len(u), gen)
                loss = loss - UNLABELED_WEIGHT * marginal_logp(model, u, ou, log_prior).mean() / L
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(b)
        print(f"  {variant} epoch {epoch + 1}/{EPOCHS} loss {total / len(perm):.4f} | {(time.time() - start) / 60:.1f} min", flush=True)
    return model, gen


splits = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(X, y))
for v, variant in enumerate(VARIANTS):
    if (time.time() - start) / 3600 > BUDGET_H * 0.6 and v:
        print("time budget reached, skipping", variant)
        break
    oof, pt = np.zeros(len(y)), np.zeros(len(T))
    for k, (tr, va) in enumerate(splits):
        unlabeled = torch.cat([Gte, Gtr[torch.tensor(va, device=device)]])  # labels of these rows are never read
        model, gen = train_fold(variant, tr, unlabeled, SEED + 100 * v + k)
        prior = math.log(y[tr].mean() / (1 - y[tr].mean()))
        oof[va] = score(model, Gtr[va], variant, gen) + prior
        pt += (score(model, Gte, variant, gen) + prior) / FOLDS
        print(f"{variant} fold {k}: AUC {roc_auc_score(y[va], oof[va]):.5f} | {(time.time() - start) / 60:.1f} min", flush=True)
        del model
        torch.cuda.empty_cache()
    print(f"{variant}: OOF AUC {roc_auc_score(y, oof):.5f}", flush=True)
    np.savez_compressed(f"gentf_ss_{variant}.npz", oof=oof.astype("float32"), pt=pt.astype("float32"))
print("DONE", flush=True)
