"""Rental prices: gradient boosting models and neural networks on five shared folds, then a blend. Runs on Kaggle (GPU T4).

- Target: models learn the log price, a power of the price, or the price itself. Going back to prices gives values that
  are too low on average, so they are multiplied by one factor measured on the training rows of the fold.
- Places: mean log price per place (exact point, block, area...), after removing the effect of room type, capacity
  and bedrooms. Computed inside each training fold, with an inner split for the training rows.
- Fixed numbers of rounds, no early stopping: no out-of-fold prediction is tuned on its own fold.
- Every model is the mean of several seeds: it costs time only, and lowers the error of each model.
- Blend: non-negative weights, scored on another split than the one used to fit them.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.model_selection import KFold

CATEGORIES = ["city", "day_type", "room_type"]
FOLDS, SEED, SMOOTHING = 5, 42, 10
START = time.time()


def load():
    root = Path("/kaggle/input")
    data = next(p.parent for d in ("*", "*/*") for p in root.glob(f"{d}/train.csv") if "rental" in str(p))
    return pd.read_csv(data / "train.csv"), pd.read_csv(data / "test.csv")


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def features(frame, centre):
    """Features that use no price. centre: median lng and lat of each city, from the training file."""
    X = frame.drop(columns=["id", "price"], errors="ignore").copy()
    for c in CATEGORIES:
        X[c] = pd.Categorical(X[c], categories=LEVELS[c])
    X["guests_per_bedroom"] = X["person_capacity"] / X["bedrooms"].clip(lower=0.5)
    lng0, lat0 = frame["city"].map(centre["lng"]).astype(float), frame["city"].map(centre["lat"]).astype(float)
    X["dx"] = (frame["lng"] - lng0) * np.cos(np.radians(lat0)) * 111.32  # km
    X["dy"] = (frame["lat"] - lat0) * 110.57
    X["diagonal"], X["antidiagonal"] = X["dx"] + X["dy"], X["dx"] - X["dy"]
    X["attraction_to_restaurant"] = X["attr_index_norm"] / (X["rest_index_norm"] + 1)
    return X


LEVELS = {
    "city": ["amsterdam", "athens", "barcelona", "berlin", "budapest", "lisbon", "london", "paris", "rome", "vienna"],
    "day_type": ["weekdays", "weekends"],
    "room_type": ["Entire home/apt", "Private room", "Shared room"],
}


def place_keys(frame):
    """Groups of listings around the same place, from the exact point to areas of about 1 km."""
    lng, lat, city = frame["lng"], frame["lat"], frame["city"].astype(str)

    def grid(a, b):
        return city + (lng / a).round().astype(int).astype(str) + "_" + (lat / b).round().astype(int).astype(str)

    room = frame["room_type"].astype(str)
    return pd.DataFrame({
        "point": grid(0.001, 0.001), "block": grid(0.005, 0.003), "area": grid(0.015, 0.01),
        "point_room": grid(0.001, 0.001) + room, "block_room": grid(0.005, 0.003) + room,
        "dist": city + frame["dist"].round(3).astype(str),
        "metro": city + frame["metro_dist"].round(3).astype(str),
        "attraction": city + frame["attr_index_norm"].round(2).astype(str),
        "restaurant": city + frame["rest_index_norm"].round(2).astype(str),
    })


def encode(keys_fit, values, keys_apply):
    """Smoothed mean of the values per place, as a difference from their overall mean, and the number of rows."""
    mean, out = values.mean(), {}
    for c in keys_fit:
        g = pd.Series(values - mean).groupby(keys_fit[c].to_numpy()).agg(["sum", "count"])
        out[f"te_{c}"] = keys_apply[c].map(g["sum"] / (g["count"] + SMOOTHING)).fillna(0).to_numpy(float)
        out[f"n_{c}"] = keys_apply[c].map(g["count"]).fillna(0).to_numpy(float)
    return pd.DataFrame(out, index=keys_apply.index)


def structure(X):
    """Describes a listing without its place. Its effect is removed from the log price before places are encoded."""
    cols = [(X[c] == v).to_numpy(float) for c, levels in (("room_type", LEVELS["room_type"]), ("person_capacity", range(2, 7)),
                                                         ("bedrooms", range(0, 7))) for v in levels]
    return np.stack([np.ones(len(X)), *cols], 1)


def fold_frames(X, K, y, tr, others):
    """Training rows with inner out-of-fold encodings, and each of the other frames encoded from the training rows."""
    M = structure(X.iloc[tr])
    coef = np.linalg.lstsq(M, np.log(y[tr]), rcond=None)[0]
    resid = np.log(y[tr]) - M @ coef
    parts = [encode(K.iloc[tr[a]], resid[a], K.iloc[tr[b]])
             for a, b in KFold(5, shuffle=True, random_state=7).split(tr)]
    return X.iloc[tr].join(pd.concat(parts)), [x.join(encode(K.iloc[tr], resid, k)) for x, k in others]


def plain(X):
    """Categories as integer codes, for models that take numbers only."""
    return X.assign(**{c: X[c].cat.codes for c in CATEGORIES}).astype("float32")


def seed_mean(fit_predict, seeds):
    """Mean of the predictions of several seeds. fit_predict(seed) returns one array per frame."""
    return [np.mean(p, axis=0) for p in zip(*(fit_predict(s) for s in range(seeds)), strict=True)]


def lightgbm_model(objective, rounds=1500, leaves=63, seeds=5):
    def run(A, t, frames):
        import lightgbm as lgb
        params = dict(objective=objective, learning_rate=0.03, num_leaves=leaves, min_data_in_leaf=30, feature_fraction=0.5,
                      bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, cat_smooth=20, verbose=-1)
        data = lgb.Dataset(A, t, free_raw_data=False)

        def one(seed):
            model = lgb.train({**params, "seed": seed}, data, rounds)
            return [model.predict(f) for f in frames]
        return seed_mean(one, seeds)
    return run


def xgboost_model(objective, rounds=2500, depth=8, seeds=5):
    def run(A, t, frames):
        import xgboost as xgb
        params = dict(objective=objective, learning_rate=0.02, max_depth=depth, min_child_weight=20, subsample=0.8,
                      colsample_bytree=0.4, reg_lambda=5, max_bin=512, device="cuda")
        data, ready = xgb.DMatrix(plain(A), t), [xgb.DMatrix(plain(f)) for f in frames]

        def one(seed):
            model = xgb.train({**params, "seed": seed}, data, rounds)
            return [model.predict(f) for f in ready]
        return seed_mean(one, seeds)
    return run


def catboost_model(rounds=6000, depth=8, seeds=5):
    def run(A, t, frames):
        from catboost import CatBoostRegressor
        ready = [f.assign(**{c: f[c].astype(str) for c in CATEGORIES}) for f in (A, *frames)]

        def one(seed):
            model = CatBoostRegressor(iterations=rounds, depth=depth, learning_rate=0.04, l2_leaf_reg=5, border_count=254,
                                      task_type="GPU", devices="0", random_seed=seed, verbose=0, allow_writing_files=False)
            model.fit(ready[0], t, cat_features=CATEGORIES)
            return [model.predict(f) for f in ready[1:]]
        return seed_mean(one, seeds)
    return run


class Waves:
    """Fixed inputs of the networks: scaled numbers, sines and cosines of each number, and one-hot categories."""

    def __init__(self, X, waves=24, seed=0):
        Z = self.numbers(X)
        self.mean, self.std = Z.mean(0), Z.std(0) + 1e-6
        spread = np.array([2.0 if c in ("dx", "dy", "diagonal", "antidiagonal", "lng", "lat") else 0.5 for c in X if c not in CATEGORIES])
        self.freq = np.random.default_rng(seed).normal(size=(waves, Z.shape[1])) * spread

    @staticmethod
    def numbers(X):
        return X.drop(columns=CATEGORIES).to_numpy(float)

    def __call__(self, X):
        Z = np.clip((self.numbers(X) - self.mean) / self.std, -6, 6)
        angles = (Z[:, None, :] * self.freq[None]).reshape(len(Z), -1)
        hot = [(X[c] == v).to_numpy(float)[:, None] for c in CATEGORIES for v in LEVELS[c]]
        return np.hstack([Z, np.sin(angles), np.cos(angles), *hot]).astype("float32")


def network(epochs=24, seeds=8, width=768):
    """Plain feed-forward network with a fixed number of epochs. Mean of several seeds."""
    def run(A, t, frames):
        import torch
        from torch import nn
        device = "cuda" if torch.cuda.is_available() else "cpu"
        mean, std, outputs = t.mean(), t.std(), [np.zeros(len(f)) for f in frames]
        target = torch.tensor((t - mean) / std, dtype=torch.float32, device=device)
        for seed in range(seeds):
            torch.manual_seed(seed)
            waves = Waves(A, seed=seed)
            V, layers = torch.tensor(waves(A), device=device), []
            size = V.shape[1]
            for drop in (0.2, 0.2, 0.1):
                layers += [nn.Linear(size, width), nn.LayerNorm(width), nn.SiLU(), nn.Dropout(drop)]
                size = width
            model = nn.Sequential(*layers, nn.Linear(size, 1)).to(device)
            batch, steps = 1024, epochs * -(-len(V) // 1024)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.03)
            schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=steps, pct_start=0.15)
            model.train()
            for _ in range(epochs):
                for i in torch.randperm(len(V), device=device).split(batch):
                    loss = ((model(V[i])[:, 0] - target[i]) ** 2).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    schedule.step()
            model.eval()
            with torch.no_grad():
                for out, f in zip(outputs, frames, strict=True):
                    parts = torch.tensor(waves(f)).split(16384)
                    out += np.concatenate([model(p.to(device))[:, 0].cpu().numpy() for p in parts]) * std / seeds + mean / seeds
        return outputs
    return run


def transform(y, power):
    """Log of the price for power 0, a power of the price otherwise."""
    return np.log(y) if power == 0 else y ** power


def to_price(v, power):
    return np.exp(v) if power == 0 else np.maximum(v, 0) ** (1 / power)


MODELS = {  # name: (model, power of the price to learn, uses the place encodings)
    "nn_log": (network(), 0, False),
    "nn_root": (network(), 0.5, False),
    "lgb_quarter": (lightgbm_model("regression"), 0.25, False),
    "lgb_root": (lightgbm_model("regression"), 0.5, False),
    "lgb_log": (lightgbm_model("regression"), 0, False),
    "lgb_log_te_small": (lightgbm_model("regression", 3000, 15), 0, True),
    "xgb_log": (xgboost_model("reg:squarederror"), 0, False),
    "xgb_price_te": (xgboost_model("reg:squarederror", 1500, 7), 1, True),
    "cat_price_te": (catboost_model(4000, 7), 1, True),
}


def cross_validate(models, X, K, y, T, KT):
    """Returns {name: (out-of-fold prices, mean test prices)}."""
    out = {m: (np.zeros(len(y)), np.zeros(len(T))) for m in models}
    for k, (tr, va) in enumerate(KFold(FOLDS, shuffle=True, random_state=SEED).split(y)):
        A_te, others_te = fold_frames(X, K, y, tr, [(X.iloc[va], K.iloc[va]), (T, KT)])
        for name, (run, power, te) in models.items():
            A, (B, C) = (A_te, others_te) if te else (X.iloc[tr], (X.iloc[va], T))
            fitted, valid, test = run(A, transform(y[tr], power), [A, B, C])
            scale = 1.0
            if power != 1:
                fitted, valid, test = (to_price(v, power) for v in (fitted, valid, test))
                scale = float((fitted * y[tr]).sum() / (fitted ** 2).sum())
            out[name][0][va] = valid * scale
            out[name][1][:] += test * scale / FOLDS
            print(f"fold {k} {name}: RMSE {rmse(y[va], valid * scale):.3f} | {(time.time() - START) / 60:.1f} min", flush=True)
    return out


def blend(P, y, seed=7):
    """Non-negative weights. Returns the blend's out-of-fold predictions on another split, and the final weights."""
    oof = np.zeros(len(y))
    for tr, va in KFold(FOLDS, shuffle=True, random_state=seed).split(y):
        oof[va] = P[va] @ nnls(P[tr], y[tr])[0]
    return oof, nnls(P, y)[0]


def main():
    train, test = load()
    y = train["price"].to_numpy(float)
    centre = train.groupby("city")[["lng", "lat"]].median()
    X, T, K, KT = features(train, centre), features(test, centre), place_keys(train), place_keys(test)
    T.index = KT.index = range(len(X), len(X) + len(T))
    preds = cross_validate(MODELS, X, K, y, T, KT)
    for name, (oof, _) in preds.items():
        print(f"{name}: OOF RMSE {rmse(y, oof):.4f}")
    P, Q = (np.stack([preds[m][i] for m in MODELS], 1) for i in (0, 1))
    oof, w = blend(P, y)
    print("weights:", {m: round(float(v), 3) for m, v in zip(MODELS, w, strict=True) if v > 0})
    best = min(rmse(y, preds[m][0]) for m in MODELS)
    print(f"CV RMSE {rmse(y, oof):.4f} | best single {best:.4f} | passed: {rmse(y, oof) < best}")
    final = np.clip(Q @ w, y.min(), y.max())
    pd.DataFrame({"id": test["id"], "price": final}).to_csv("submission.csv", index=False)
    np.savez_compressed("models.npz", names=np.array(list(MODELS)), oof=P.astype("float32"), pt=Q.astype("float32"))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
