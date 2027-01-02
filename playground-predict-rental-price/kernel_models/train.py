"""Rental prices: boosted trees and neural networks on five shared folds, a blend, then a correction. Runs on Kaggle (GPU T4).

- Target: some models learn the log price or a power of it. Going back to prices gives values that are too low on average,
  so they are multiplied by one factor measured on the training rows of the fold. The others learn the price with a Tweedie
  loss: the error that is tolerated grows with the price, and the forecast stays the mean.
- Crowding: how many listings share an exact longitude, latitude, distance... counted on train and test, without prices.
- Two-school network: it also learns from 51,707 real Airbnb listings (CC0), with a separate output for each source.
- Places: mean log price per place, computed inside each training fold, with an inner split for the training rows.
- Fixed numbers of rounds, no early stopping: no out-of-fold prediction is tuned on its own fold.
- Blend: non-negative weights, scored on another split than the one used to fit them.
- Correction: groups of listings (a longitude in a city, a rating...) that are priced too low or too high in every fold.
  Learned for a fold from models that saw neither that fold nor the corrected row.

Every prediction comes from models trained here. Ideas borrowed from public notebooks are credited in the README.
"""
import itertools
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


def load_real():
    """The real Airbnb listings (Gyodi and Nawaro, CC0), with the columns of the competition."""
    parts = []
    for path in sorted(Path("/kaggle/input").rglob("*_week*.csv")):
        city, day = path.stem.split("_")
        parts.append(pd.read_csv(path).assign(city=city, day_type=day))
    real = pd.concat(parts, ignore_index=True).rename(columns={"realSum": "price"})
    real["host_is_superhost"] = real["host_is_superhost"].astype(int)
    real["price"] = real["price"].clip(upper=5600)  # a few real prices are ten times above any price of the competition
    return real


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


PLACE = ["lng", "lat", "dist", "metro_dist", "attr_index_norm", "rest_index_norm"]


def crowding(X, frame, pool):
    """Adds the number of listings of the pool (train and test, no price) that share exact values, and two combined columns."""
    X = X.copy()
    X["host_type"] = (frame["multi"] + 2 * frame["biz"]).to_numpy()  # by position: the test rows are numbered differently
    X["beds_and_guests"] = (frame["bedrooms"] * 10 + frame["person_capacity"]).to_numpy()
    for cols in (["lng", "lat"], *([c] for c in PLACE)):
        keys = ["city", *cols]
        counts = pool.groupby(keys).size().rename("n").reset_index()
        X["n_" + "_".join(cols)] = frame[keys].merge(counts, on=keys, how="left")["n"].to_numpy(float)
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


def lightgbm_model(objective, rounds=1500, leaves=63, seeds=3, **more):
    def run(A, t, frames):
        import lightgbm as lgb
        params = dict(objective=objective, learning_rate=0.03, num_leaves=leaves, min_data_in_leaf=30, feature_fraction=0.5,
                      bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, cat_smooth=20, verbose=-1, **more)
        data = lgb.Dataset(A, t, free_raw_data=False)

        def one(seed):
            model = lgb.train({**params, "seed": seed}, data, rounds)
            return [model.predict(f) for f in frames]
        return seed_mean(one, seeds)
    return run


def xgboost_model(objective, rounds=2500, depth=8, seeds=5, **more):
    def run(A, t, frames):
        import xgboost as xgb
        params = dict(objective=objective, learning_rate=0.02, max_depth=depth, min_child_weight=20, subsample=0.8,
                      colsample_bytree=0.4, reg_lambda=5, max_bin=512, device="cuda", **more)
        data, ready = xgb.DMatrix(plain(A), t), [xgb.DMatrix(plain(f)) for f in frames]

        def one(seed):
            model = xgb.train({**params, "seed": seed}, data, rounds)
            return [model.predict(f) for f in ready]
        return seed_mean(one, seeds)
    return run


def catboost_model(rounds=6000, depth=8, seeds=5, loss="RMSE"):
    def run(A, t, frames):
        from catboost import CatBoostRegressor
        ready = [f.assign(**{c: f[c].astype(str) for c in CATEGORIES}) for f in (A, *frames)]

        def one(seed):
            model = CatBoostRegressor(iterations=rounds, depth=depth, learning_rate=0.04, l2_leaf_reg=5, border_count=254,
                                      loss_function=loss, task_type="GPU", devices="0", random_seed=seed, verbose=0,
                                      allow_writing_files=False)
            model.fit(ready[0], t, cat_features=CATEGORIES)
            return [model.predict(f, prediction_type="Exponent" if "Tweedie" in loss else "RawFormulaVal") for f in ready[1:]]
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


class Steps:
    """Inputs of the two-school network: each number cut into steps (piecewise linear), and one-hot categories."""

    def __init__(self, X, pool, bins=32):
        self.ranks = {(city, c): np.sort(g[c].to_numpy(float)) for city, g in pool.groupby("city") for c in PLACE}
        Z = self.numbers(X)
        self.edges = [np.unique(np.quantile(Z[:, i], np.linspace(0, 1, bins + 1))) for i in range(Z.shape[1])]

    def numbers(self, X):
        """The numbers of the listing, and the rank of its place values among the listings of its city."""
        ranks, city = np.zeros((len(X), len(PLACE))), X["city"].astype(str).to_numpy()
        for name in np.unique(city):
            rows = city == name
            for i, c in enumerate(PLACE):
                known, v = self.ranks[name, c], X[c].to_numpy(float)[rows]
                ranks[rows, i] = (np.searchsorted(known, v, "left") + np.searchsorted(known, v, "right")) / 2 / len(known)
        return np.hstack([X.drop(columns=CATEGORIES).to_numpy(float), ranks])

    def __call__(self, X):
        Z = self.numbers(X)
        steps = [np.clip((Z[:, i:i + 1] - e[:-1]) / np.maximum(np.diff(e), 1e-9), 0, 1) for i, e in enumerate(self.edges)]
        hot = [(X[c] == v).to_numpy(float)[:, None] for c in CATEGORIES for v in LEVELS[c]]
        both = [a * b for a in hot[:len(LEVELS["city"])] for b in hot[-len(LEVELS["room_type"]):]]
        return np.hstack([*steps, *hot, *both]).astype("float32")


def two_school_network(real, pool, epochs=16, seeds=5, width=512, members=8, drops=(0.25, 0.25, 0.15), decay=0.02, second=0.25, bins=32):
    """Network trained on the competition rows and, as a second task, on the real listings. Learns the price itself.

    The members share their weights but each sees the inputs with its own signs. Each has three outputs per source, trained
    with Tweedie powers 1.3, 1.6 and 2. The prediction is the mean of all outputs, with averaged weights.
    """
    def run(A, t, frames):
        import torch
        from torch import nn
        device = "cuda" if torch.cuda.is_available() else "cpu"
        steps_of, powers = Steps(A, pool, bins), torch.tensor([1.3, 1.6], device=device)

        def tensor(a):
            return torch.tensor(np.asarray(a, dtype="float32"), device=device)

        class Net(nn.Module):
            def __init__(self, size):
                super().__init__()
                self.signs = nn.Parameter(torch.sign(torch.randn(members, size)))
                layers = []
                for drop in drops:
                    layers += [nn.Linear(size, width), nn.LayerNorm(width), nn.SiLU(), nn.Dropout(drop)]
                    size = width
                self.body = nn.Sequential(*layers)
                self.weight = nn.Parameter(torch.zeros(2, members, width, 3))
                self.bias = nn.Parameter(torch.zeros(2, members, 3))

            def forward(self, x, source):
                return torch.einsum("bmw,mwo->bmo", self.body(x[:, None] * self.signs), self.weight[source]) + self.bias[source]

        def loss_of(f, price):
            price, g = price[:, None, None], f[..., :2]
            tweedie = (-price * torch.exp(g * (1 - powers)) / (1 - powers) + torch.exp(g * (2 - powers)) / (2 - powers)).mean()
            return (2 * tweedie + (price * torch.exp(-f[..., 2:]) + f[..., 2:]).mean()) / 3

        inputs = tensor(steps_of(A)), tensor(steps_of(real[0]))
        prices = tensor(t / t.mean()), tensor(real[1] / real[1].mean())
        outputs = [np.zeros(len(f)) for f in frames]
        for seed in range(seeds):
            torch.manual_seed(seed)
            net, batch = Net(inputs[0].shape[1]).to(device), 2048
            optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=decay)
            schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=epochs * -(-len(A) // batch), pct_start=0.1)
            mean = [w.detach().clone() for w in net.parameters()]
            net.train()
            for _ in range(epochs):
                for i in torch.randperm(len(A), device=device).split(batch):
                    loss = loss_of(net(inputs[0][i], 0), prices[0][i])
                    if second:
                        j = torch.randint(len(inputs[1]), (max(len(i) // 4, 1),), device=device)
                        loss = loss + second * loss_of(net(inputs[1][j], 1), prices[1][j])
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    optimizer.step()
                    schedule.step()
                    with torch.no_grad():
                        torch._foreach_lerp_(mean, list(net.parameters()), 0.003)
            net.eval()
            with torch.no_grad():
                for w, m in zip(net.parameters(), mean, strict=True):
                    w.copy_(m)
                for out, f in zip(outputs, frames, strict=True):
                    parts = tensor(steps_of(f)).split(4096)
                    out += np.concatenate([torch.exp(net(p, 0)).mean((1, 2)).cpu().numpy() for p in parts]) * t.mean() / seeds
        return outputs
    return run


def transform(y, power):
    """Log of the price for power 0, a power of the price otherwise."""
    return np.log(y) if power == 0 else y ** power


def to_price(v, power):
    return np.exp(v) if power == 0 else np.maximum(v, 0) ** (1 / power)


def models(real, pool):
    """{name: (model, power of the price to learn, inputs)}. Inputs: plain, crowd (with the counts) or places (with the encodings)."""
    tweedie = dict(tweedie_variance_power=1.5)
    return {
        "nn_two": (two_school_network(real, pool), 1, "plain"),
        "nn_one": (two_school_network(real, pool, second=0), 1, "plain"),  # the same without the real listings
        "nn_log": (network(), 0, "plain"),
        "lgb_tweedie": (lightgbm_model("tweedie", 650, **tweedie), 1, "crowd"),
        "lgb_log": (lightgbm_model("regression", 1200), 0, "crowd"),
        "lgb_quarter": (lightgbm_model("regression", 1200), 0.25, "crowd"),
        "xgb_tweedie": (xgboost_model("reg:tweedie", 1300, 8, tweedie_variance_power=1.8), 1, "crowd"),
        "xgb_log": (xgboost_model("reg:squarederror"), 0, "crowd"),
        "cat_price_te": (catboost_model(4000, 7, 3), 1, "places"),
    }


def cross_validate(models, X, K, y, T, KT, crowd=None):
    """Returns {name: (out-of-fold prices, mean test prices)}. crowd: the two frames with the counts."""
    out = {m: (np.zeros(len(y)), np.zeros(len(T))) for m in models}
    for k, (tr, va) in enumerate(KFold(FOLDS, shuffle=True, random_state=SEED).split(y)):
        A_te, (B_te, C_te) = fold_frames(X, K, y, tr, [(X.iloc[va], K.iloc[va]), (T, KT)])
        kinds = {"plain": (X.iloc[tr], X.iloc[va], T), "places": (A_te, B_te, C_te)}
        if crowd is not None:
            kinds["crowd"] = (crowd[0].iloc[tr], crowd[0].iloc[va], crowd[1])
        for name, (run, power, kind) in models.items():
            A, B, C = kinds[kind]
            scale = 1.0
            if power == 1:
                unit = y[tr].mean()  # Tweedie losses are more stable around 1
                valid, test = (v * unit for v in run(A, y[tr] / unit, [B, C]))
            else:
                fitted, valid, test = (to_price(v, power) for v in run(A, transform(y[tr], power), [A, B, C]))
                scale = float((fitted * y[tr]).sum() / (fitted ** 2).sum())
            out[name][0][va] = valid * scale
            out[name][1][:] += test * scale / FOLDS
            print(f"fold {k} {name}: RMSE {rmse(y[va], valid * scale):.3f} | {(time.time() - START) / 60:.1f} min", flush=True)
    return out


def folds_of(n):
    fold = np.zeros(n, int)
    for k, (_, va) in enumerate(KFold(FOLDS, shuffle=True, random_state=SEED).split(fold)):
        fold[va] = k
    return fold


def honest_pairs(model, X, y):
    """Column j: the price of each row, from a model that saw neither the row's fold nor fold j. Empty for the rows of fold j."""
    fold, out = folds_of(len(y)), np.full((len(y), FOLDS), np.nan)
    for i, j in itertools.combinations(range(FOLDS), 2):
        tr, a, b = np.flatnonzero((fold != i) & (fold != j)), np.flatnonzero(fold == i), np.flatnonzero(fold == j)
        out[a, j], out[b, i] = (v * y[tr].mean() for v in model(X.iloc[tr], y[tr] / y[tr].mean(), [X.iloc[a], X.iloc[b]]))
    return out


def group_codes(frame):
    """Families of groups: each value of a rating or of a place column, alone or within a city, a room type, a number of bedrooms."""
    G = frame.assign(host=frame["multi"] + 2 * frame["biz"]).rename(columns={
        "guest_satisfaction_overall": "rating", "room_type": "room", "person_capacity": "guests"})
    families = [["rating"], ["city", "rating"], ["city", "room", "rating"], ["city", "host", "rating"], ["guests", "bedrooms", "rating"],
                ["city", "lng", "lat"]]
    families += [[*a, c] for c in PLACE for a in ([], ["city"], ["city", "room"], ["city", "bedrooms"])]
    return [G.groupby(f, sort=False, observed=True).ngroup().to_numpy() for f in families]


def group_effects(miss, weight, codes, rows, penalty=1000, rounds=6):
    """One correction per group, all families fitted together and pulled towards zero. miss: price / forecast - 1 of the rows."""
    left, effects = miss.copy(), [np.zeros(c.max() + 1) for c in codes]
    for _ in range(rounds):
        for e, c in zip(effects, codes, strict=True):
            g = c[rows]
            left += e[g]
            e[:] = np.bincount(g, weight * left, len(e)) / (np.bincount(g, weight, len(e)) + penalty)
            left -= e[g]
    return effects


def correction(pairs, y, codes, n_all):
    """Factor by which to multiply the forecast of each row, train then test. A training row never uses its own fold."""
    fold, n, out = folds_of(len(y)), len(y), np.ones(n_all)
    for j in range(FOLDS + 1):
        rows, use = (np.flatnonzero(fold != j), np.flatnonzero(fold == j)) if j < FOLDS else (np.arange(n), np.arange(n, n_all))
        forecast = pairs[rows, j] if j < FOLDS else np.nanmean(pairs, 1)
        effects = group_effects(y[rows] / forecast - 1, (forecast / y.mean()) ** 0.2, codes, rows)
        out[use] += sum(e[c[use]] for e, c in zip(effects, codes, strict=True))
    return out


def blend(P, y, seed=7):
    """Non-negative weights. Returns the blend's out-of-fold predictions on another split, and the final weights."""
    oof = np.zeros(len(y))
    for tr, va in KFold(FOLDS, shuffle=True, random_state=seed).split(y):
        oof[va] = P[va] @ nnls(P[tr], y[tr])[0]
    return oof, nnls(P, y)[0]


def disagreement(P, Q):
    """For each model, its distance to the median model on the test rows divided by the same on the training rows. Close to 1 when
    the test inputs are built like the training ones."""
    train_gap, test_gap = (np.sqrt(((M - np.median(M, 1, keepdims=True)) ** 2).mean(0)) for M in (P, Q))
    return test_gap / np.maximum(train_gap, 1e-9)


def main():
    train, test = load()
    y, pool = train["price"].to_numpy(float), pd.concat([train.drop(columns="price"), test], ignore_index=True)
    centre = train.groupby("city")[["lng", "lat"]].median()
    X, T, K, KT = features(train, centre), features(test, centre), place_keys(train), place_keys(test)
    T.index = KT.index = range(len(X), len(X) + len(T))
    crowd = crowding(X, train, pool), crowding(T, test, pool)
    real = load_real()
    todo = models((features(real[[c for c in train if c != "id"]], centre), real["price"].to_numpy(float)), pool)
    preds = cross_validate(todo, X, K, y, T, KT, crowd)
    for name, (oof, _) in preds.items():
        print(f"{name}: OOF RMSE {rmse(y, oof):.4f}")
    P, Q = (np.stack([preds[m][i] for m in todo], 1) for i in (0, 1))
    ratio = disagreement(P, Q)
    healthy = bool((ratio < 1.25).all())
    print("test / train disagreement:", np.round(ratio, 2).tolist(), "healthy:", healthy)
    oof, w = blend(P, y)
    print("weights:", {m: round(float(v), 3) for m, v in zip(todo, w, strict=True) if v > 0})
    pairs = honest_pairs(xgboost_model("reg:tweedie", 1100, 8, 2, tweedie_variance_power=1.8), crowd[0], y)
    factor = correction(pairs, y, group_codes(pool), len(pool))
    fixed, fold = oof * factor[:len(y)], folds_of(len(y))
    change = [rmse(y[fold == k], fixed[fold == k]) - rmse(y[fold == k], oof[fold == k]) for k in range(FOLDS)]
    print("change brought by the correction, per fold:", np.round(change, 3).tolist())
    print(f"blend {rmse(y, oof):.4f} | corrected {rmse(y, fixed):.4f}")
    helps = rmse(y, fixed) < rmse(y, oof)
    final = Q @ w * (factor[len(y):] if helps else 1)
    best, score = min(rmse(y, preds[m][0]) for m in todo), min(rmse(y, fixed), rmse(y, oof))
    print(f"CV RMSE {score:.4f} | best single {best:.4f} | passed: {score < best and healthy}")
    pd.DataFrame({"id": test["id"], "price": np.clip(final, y.min(), y.max())}).to_csv("submission.csv", index=False)
    np.savez_compressed("models.npz", names=np.array(list(todo)), oof=P.astype("float32"), pt=Q.astype("float32"),
                        factor=factor.astype("float32"), pairs=pairs.astype("float32"))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
