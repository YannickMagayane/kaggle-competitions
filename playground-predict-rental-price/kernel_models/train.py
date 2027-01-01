"""Rental prices: gradient boosting models on five shared folds, then a blend. Runs on Kaggle (GPU T4).

- Target: most models learn the log price. exp of a mean log price is too low on average, so the predictions are
  multiplied by one factor measured on the training rows of the fold. Others learn the price itself.
- Places: mean log price per place (exact point, block, area...), after removing the effect of room type, capacity
  and bedrooms. Computed inside each training fold, with an inner split for the training rows.
- Fixed numbers of rounds, no early stopping: no out-of-fold prediction is tuned on its own fold.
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


def lightgbm_model(objective, rounds=1500, leaves=63):
    def run(A, t, frames):
        import lightgbm as lgb
        params = dict(objective=objective, learning_rate=0.03, num_leaves=leaves, min_data_in_leaf=30, feature_fraction=0.5,
                      bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, cat_smooth=20, verbose=-1, seed=0)
        model = lgb.train(params, lgb.Dataset(A, t), rounds)
        return [model.predict(f) for f in frames]
    return run


def xgboost_model(objective, rounds=2500, depth=8):
    def run(A, t, frames):
        import xgboost as xgb
        params = dict(objective=objective, learning_rate=0.02, max_depth=depth, min_child_weight=20, subsample=0.8,
                      colsample_bytree=0.4, reg_lambda=5, max_bin=512, device="cuda", seed=0)
        model = xgb.train(params, xgb.DMatrix(plain(A), t), rounds)
        return [model.predict(xgb.DMatrix(plain(f))) for f in frames]
    return run


def catboost_model(rounds=6000, depth=8):
    def run(A, t, frames):
        from catboost import CatBoostRegressor
        ready = [f.assign(**{c: f[c].astype(str) for c in CATEGORIES}) for f in (A, *frames)]
        model = CatBoostRegressor(iterations=rounds, depth=depth, learning_rate=0.04, l2_leaf_reg=5, border_count=254,
                                  task_type="GPU", devices="0", random_seed=0, verbose=0, allow_writing_files=False)
        model.fit(ready[0], t, cat_features=CATEGORIES)
        return [model.predict(f) for f in ready[1:]]
    return run


MODELS = {  # name: (model, learns the log price, uses the place encodings)
    "lgb_log": (lightgbm_model("regression"), True, False),
    "lgb_log_te": (lightgbm_model("regression"), True, True),
    "lgb_log_te_small": (lightgbm_model("regression", 3000, 15), True, True),
    "lgb_tweedie_te": (lightgbm_model("tweedie"), False, True),
    "xgb_log": (xgboost_model("reg:squarederror"), True, False),
    "xgb_log_te": (xgboost_model("reg:squarederror"), True, True),
    "xgb_gamma_te": (xgboost_model("reg:gamma"), False, True),
    "xgb_price_te": (xgboost_model("reg:squarederror", 1500, 7), False, True),
    "cat_log": (catboost_model(), True, False),
    "cat_log_te": (catboost_model(), True, True),
    "cat_price_te": (catboost_model(4000, 7), False, True),
}


def cross_validate(models, X, K, y, T, KT):
    """Returns {name: (out-of-fold prices, mean test prices)}."""
    out = {m: (np.zeros(len(y)), np.zeros(len(T))) for m in models}
    for k, (tr, va) in enumerate(KFold(FOLDS, shuffle=True, random_state=SEED).split(y)):
        A_te, others_te = fold_frames(X, K, y, tr, [(X.iloc[va], K.iloc[va]), (T, KT)])
        for name, (run, log, te) in models.items():
            A, (B, C) = (A_te, others_te) if te else (X.iloc[tr], (X.iloc[va], T))
            fitted, valid, test = run(A, np.log(y[tr]) if log else y[tr], [A, B, C])
            scale = 1.0
            if log:
                fitted, valid, test = np.exp(fitted), np.exp(valid), np.exp(test)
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
